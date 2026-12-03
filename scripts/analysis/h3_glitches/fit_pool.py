"""
Self-supervised fitting of a rank-1 weight edit on an unlabelled crop pool: glitches are the outlier tokens of the
16 px pooled error against the FLUX.2 encoded H3 decode. The edit is fitted to remove the error excess above the
pool's QUANTILE threshold at the baseline outlier tokens while keeping all other tokens unchanged. Evaluated on the
labelled dev / held-out glitch spots (never used for fitting) and the controls.

usage: python fit_pool.py LAYER [STEPS] [PRESERVATION_WEIGHT]
"""

import json
import sys

import torch
import torch.nn.functional as functional
from fit_rank1 import RankOneEdit, model_inputs, prefix, resolve, run_from
from harness import load_cases
from intervene import Bench, describe

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")
QUANTILE = 0.99
BATCH_SIZE = 32
LEARNING_RATE = 3e-3


def pooled_error(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    returns:
        error: [N, 32, 32], channel norm of the 16 px pooled difference
    """
    return functional.avg_pool2d(output - target, 2).norm(dim=1)


def inner_mask(count: int) -> torch.Tensor:
    mask = torch.zeros(count, 32, 32, dtype=torch.bool)
    mask[:, 4:-4, 4:-4] = True
    return mask


def main() -> None:
    layer_name = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    preservation_weight = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
    bench = Bench()
    model = bench.model
    model.requires_grad_(False)
    layer, start = resolve(model, layer_name)
    pool = load_cases(f"{TEMPORARY}/cases_pool.pt")
    cached_tokens, cached_inputs, baselines = [], [], []
    with torch.no_grad():
        for case in pool:
            inputs = model_inputs(model, case)
            tokens = prefix(model, inputs, start)
            baselines.append(run_from(model, inputs, tokens, start).cpu())
            cached_tokens.append(tokens.cpu())
            cached_inputs.append(
                {key: value.cpu() for key, value in inputs.items() if key in ("noise", "base", "condition")}
            )
    shift_mask = model_inputs(model, pool[0])["shift_mask"]
    baseline = torch.cat(baselines)
    targets = torch.cat([case.target for case in pool])
    error = pooled_error(baseline, targets)
    inner = inner_mask(len(pool))
    threshold = float(error[inner].quantile(QUANTILE))
    outliers = (error > threshold) & inner
    dilated = functional.max_pool2d(outliers.float()[:, None], 3, stride=1, padding=1)[:, 0].bool()
    preserve = inner & ~dilated
    preserve_tokens = preserve.repeat_interleave(2, 1).repeat_interleave(2, 2)[:, None].float()
    baseline_excess = (error - threshold).clamp_min(0).pow(2)[outliers].sum()
    print(
        f"pool {len(pool)} crops, threshold {threshold:.3f}, outlier tokens {int(outliers.sum())} in {int(outliers.flatten(1).any(1).sum())} crops",
        flush=True,
    )
    edit = RankOneEdit(layer)
    optimizer = torch.optim.Adam([edit.a, edit.b], lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(0)
    weights = outliers.flatten(1).any(1).float() * 3 + 1
    for step in range(steps):
        batch = torch.multinomial(weights, BATCH_SIZE, replacement=False, generator=generator)
        optimizer.zero_grad()
        excess_value, preservation_value = 0.0, 0.0
        for index in batch.tolist():
            inputs = {key: value.cuda() for key, value in cached_inputs[index].items()}
            inputs["shift_mask"] = shift_mask
            output = run_from(model, inputs, cached_tokens[index].cuda(), start)
            current = pooled_error(output, targets[index : index + 1].cuda())[0]
            excess = (
                (current - threshold).clamp_min(0).pow(2)[outliers[index].cuda()].sum()
                / baseline_excess
                * len(pool)
                / BATCH_SIZE
            )
            keep = preserve_tokens[index : index + 1].cuda()
            reference = baselines[index].cuda()
            preservation = (
                ((output - reference).pow(2) * keep).sum() / ((reference.pow(2) * keep).sum() + 1e-6) / BATCH_SIZE
            )
            loss = excess + preservation_weight * preservation
            loss.backward()
            excess_value += float(excess.detach())
            preservation_value += float(preservation.detach())
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            print(
                f"  step {step:4d} batch excess (pool units) {excess_value:.3f} preservation {preservation_value:.2e}",
                flush=True,
            )
    with torch.inference_mode():
        result = bench.evaluate([])
    edit.remove()
    print(describe(f"pool rank-1 {layer_name}", result), flush=True)
    tag = f"{layer_name}_w{int(preservation_weight)}"
    torch.save({"layer": layer_name, "delta": edit.delta().cpu()}, f"{TEMPORARY}/pool_{tag}.pt")
    json.dump(
        {key: value for key, value in result.items() if key != "outputs"},
        open(f"{TEMPORARY}/pool_{tag}.json", "w"),
        indent=1,
    )


if __name__ == "__main__":
    main()
