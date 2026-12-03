"""
Gradient descent as a fitting tool for a surgical weight edit: a rank-1 update dW = a b^T of ONE linear layer of the
student, fitted to reduce the spot excess on the dev glitch cases while keeping the outputs unchanged on preservation
crops (1024 controls, random 2-4 MP crops) and away from the spots. The residual stream entering the edited block is
cached, so only the remaining blocks are differentiated. Held-out glitch cases are never used for fitting.

usage: python fit_rank1.py LAYER [LAYER ...]   with LAYER like "15.attention_output", "17.feed_forward_output",
       "12.feed_forward_input", "output"
"""

import json
import sys
from trace import contrast_loss

import torch
from evaluation import spot_mask
from harness import HFF, load_cases
from steppe.flux_transformer import WINDOW_SIZE, shifted_window_mask

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")
STEPS = 150
LEARNING_RATE = 3e-3
PRESERVATION_WEIGHT = 100.0


def model_inputs(model, case) -> dict:
    device = "cuda"
    source = case.source.to(device)
    noise = case.noise.to(device)
    base = model.linear_base(source)
    count = 1
    condition = model.conditioning(
        torch.ones(count, device=device),
        torch.full((count,), HFF, device=device),
        torch.ones(count, dtype=torch.bool, device=device),
        torch.ones(count, device=device),
    )
    stacked = torch.cat([noise, base], dim=1)
    features = model.input_conv(stacked) + model.source_encoder(source)
    tokens = features.permute(0, 2, 3, 1).contiguous()
    shift_mask = shifted_window_mask(tokens.shape[1], tokens.shape[2], WINDOW_SIZE // 2, tokens.device)
    return {"tokens": tokens, "condition": condition, "shift_mask": shift_mask, "noise": noise, "base": base}


def run_from(model, inputs: dict, tokens: torch.Tensor, start: int) -> torch.Tensor:
    """
    returns:
        latents: [1, 32, 64, 64], FLUX.2 model space
    """
    for block in model.blocks[start:]:
        tokens = block(tokens, inputs["condition"], inputs["shift_mask"])
    shift, scale = model.output_modulation(inputs["condition"])[:, None, None, :].chunk(2, dim=-1)
    velocity = model.output(model.output_norm(tokens) * (1 + scale) + shift).permute(0, 3, 1, 2)
    return model.from_residual(inputs["noise"].float() - velocity.float(), inputs["base"])


@torch.no_grad()
def prefix(model, inputs: dict, start: int) -> torch.Tensor:
    tokens = inputs["tokens"]
    for block in model.blocks[:start]:
        tokens = block(tokens, inputs["condition"], inputs["shift_mask"])
    return tokens


class RankOneEdit:
    """Forward hook adding x b^T a^T (rank-1 update of the layer weight) to a linear layer's output."""

    def __init__(self, layer: torch.nn.Linear) -> None:
        self.a = torch.zeros(layer.out_features, device="cuda", requires_grad=True)
        self.b = (torch.randn(layer.in_features, device="cuda") / layer.in_features**0.5).requires_grad_(True)
        self.handle = layer.register_forward_hook(
            lambda module, inputs, output: output + (inputs[0] @ self.b)[..., None] * self.a
        )

    def delta(self) -> torch.Tensor:
        return torch.outer(self.a.detach(), self.b.detach())

    def remove(self) -> None:
        self.handle.remove()


def resolve(model, name: str) -> tuple[torch.nn.Linear, int]:
    if name == "output":
        return model.output, len(model.blocks)
    block_index, layer_name = name.split(".")
    return getattr(model.blocks[int(block_index)], layer_name), int(block_index)


def outside_spot_mask(cases: list) -> torch.Tensor:
    """
    returns:
        mask: [N, 1, 64, 64] FLUX tokens outside the spot windows and the 4 token crop border
    """
    keep = ~spot_mask(cases)
    keep[:, :4] = keep[:, -4:] = False
    keep[:, :, :4] = keep[:, :, -4:] = False
    return keep.repeat_interleave(2, 1).repeat_interleave(2, 2)[:, None].float()


def fit(model, layer_name: str, dev: list, preserve: list) -> RankOneEdit:
    layer, start = resolve(model, layer_name)
    model.requires_grad_(False)
    cached = []
    for case in dev + preserve:
        inputs = model_inputs(model, case)
        tokens = prefix(model, inputs, start)
        with torch.no_grad():
            baseline = run_from(model, inputs, tokens, start)
        cached.append((case, inputs, tokens, baseline))
    baseline_dev_excess = contrast_loss(torch.cat([entry[3] for entry in cached[: len(dev)]]), dev).sum()
    edit = RankOneEdit(layer)
    optimizer = torch.optim.Adam([edit.a, edit.b], lr=LEARNING_RATE)
    for step in range(STEPS):
        optimizer.zero_grad()
        excess_total, preservation_total = 0.0, 0.0
        for index, (case, inputs, tokens, baseline) in enumerate(cached):
            output = run_from(model, inputs, tokens, start)
            keep = outside_spot_mask([case]).cuda()
            preservation = ((output - baseline).pow(2) * keep).sum() / (baseline.pow(2) * keep).sum()
            loss = PRESERVATION_WEIGHT * preservation / len(cached)
            if index < len(dev):
                excess = contrast_loss(output, [case]).sum() / baseline_dev_excess
                loss = loss + excess
                excess_total += float(excess)
            preservation_total += float(preservation) / len(cached)
            loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == STEPS - 1:
            print(
                f"  {layer_name} step {step:3d} dev excess {excess_total:.3f} preservation rel. sq. change {preservation_total:.2e}",
                flush=True,
            )
    return edit


if __name__ == "__main__":
    from intervene import Bench, describe

    bench = Bench()
    dev, preserve = bench.splits["dev"], load_cases(f"{TEMPORARY}/cases_preserve.pt") + bench.splits["control"]
    results = {}
    for layer_name in sys.argv[1:]:
        edit = fit(bench.model, layer_name, dev, preserve)
        with torch.inference_mode():
            result = bench.evaluate([])
        edit.remove()
        print(describe(f"rank-1 {layer_name}", result), flush=True)
        layer, _ = resolve(bench.model, layer_name)
        torch.save(
            {"layer": layer_name, "delta": edit.delta().cpu(), "weight_norm": float(layer.weight.norm())},
            f"{TEMPORARY}/rank1_{layer_name}.pt",
        )
        results[layer_name] = {key: value for key, value in result.items() if key != "outputs"}
    json.dump(results, open(f"{TEMPORARY}/rank1_results_{'_'.join(sys.argv[1:])[:60]}.json", "w"), indent=1)
