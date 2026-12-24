"""Compare partial and full sampler gradients on clean training crops at fixed weights and noise."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).parent))
from check_readout import load, pairs
from texture_v1 import Objective

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "flow_gradients"


def coefficients(candidate: Tensor, target: Tensor) -> Tensor:
    """Same-shape nonempty gradients to FP64 scalar products for both norms and the cross term."""
    first, second = candidate.float().flatten(), target.float().flatten()
    return torch.stack([first @ first, second @ second, first @ second]).double()


def geometry(stats: Tensor) -> dict:
    """[3] summed gradient scalar products to length ratio, cosine and relative error."""
    a, b, c = stats.tolist()
    if min(a, b) <= 0 or not stats.isfinite().all():
        raise ValueError(stats)
    return dict(
        norm_ratio=(a / b) ** 0.5,
        cosine=c / (a * b) ** 0.5,
        relative_rms=(max(0, a + b - 2 * c) / b) ** 0.5,
    )


def rgb_adjoint(
    model: Transport, objective: Objective, local: Tensor, raw: Tensor, truth: Tensor
) -> Tensor:
    """Native crop and [B,32,32,32] raw predictions with signed [B,3,256,256] RGB to dL/draw."""
    source = raw.detach().requires_grad_(True)
    predicted = model.rgb(model.readout_inputs(local, source)).float()
    loss = 0.65 * (predicted - truth).abs().mean() + 0.25 * objective(predicted, truth)[0]
    return torch.autograd.grad(loss, source)[0].detach()


def run(index: int, start: int, count: int, batch: int, seed: int) -> dict:
    """Aggregate scalar products over identically sampled non-overlapping training batches."""
    model = load(index, "model")
    if not isinstance(model, Transport) or model.calls < 2 or count < batch or count % batch:
        raise ValueError((index, count, batch))
    blocks = len(model.predictor.blocks)
    selected = {
        "input": "input_conv.weight",
        "time": "conditioning.sigma_projection.2.weight",
        "begin": "blocks.0.attention_output.weight",
        "middle": f"blocks.{blocks // 2}.attention_output.weight",
        "end": f"blocks.{blocks - 1}.attention_output.weight",
        "output": "output.weight",
    }
    tensors = [
        model.predictor.get_parameter(name).requires_grad_(True) for name in selected.values()
    ]
    names = [*selected, "guidance"]
    objective = Objective({}, 0.6).eval().requires_grad_(False)
    random = torch.Generator().manual_seed(seed)
    stats = defaultdict(list)
    for offset in range(start, start + count, batch):
        truth, crop, frame, _ = pairs(model.source, offset, batch, torch.device("cpu"))
        with torch.no_grad():
            base = model.base(frame)[:, :, 48:80, 48:80].contiguous(
                memory_format=torch.channels_last
            )
            grid = model.context(frame)[:, :, 24:40, 24:40].contiguous(
                memory_format=torch.channels_last
            )
            shared = model.guidance(grid)
            noise = torch.randn(base.shape, generator=random) * model.noise
        shared.requires_grad_(True)
        for calls in reversed(range(1, model.calls + 1)):
            raw = model.sample(base, shared, noise, gradient_calls=calls)
            if calls == model.calls:
                expected = raw.detach()
                adjoint = rgb_adjoint(model, objective, crop, raw, truth)
            else:
                torch.testing.assert_close(raw, expected, atol=0, rtol=0)
            gradient = torch.autograd.grad(raw, [*tensors, shared], grad_outputs=adjoint)
            if calls == model.calls:
                reference = gradient
            else:
                stats[calls].append(
                    torch.stack(
                        [coefficients(x, y) for x, y in zip(gradient, reference, strict=True)]
                    )
                )
    summaries = {}
    for calls, values in sorted(stats.items()):
        matrix = torch.stack(values)
        summaries[calls] = {
            name: geometry(row) for name, row in zip(names, matrix.sum(0), strict=True)
        }
        summaries[calls]["parameters"] = geometry(matrix[:, :-1].sum((0, 1)))
        summaries[calls]["batch_cosines"] = [geometry(x)["cosine"] for x in matrix[:, :-1].sum(1)]
    return dict(
        number=index,
        checkpoint="model",
        source=model.source,
        calls=model.calls,
        noise=model.noise,
        start=start,
        count=count,
        batch=batch,
        seed=seed,
        parameters=selected,
        statistics=summaries,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", nargs="+", type=int)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--start", type=int, default=404)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=32095)
    args = parser.parse_args()
    if min(args.count, args.batch) < 1 or args.start < 0:
        parser.error("Use a nonnegative start and positive batch and count")
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for index in args.numbers:
        entry = run(index, args.start, args.count, args.batch, args.seed)
        with (OUTPUT / f"{index:04d}_{args.start}_{args.count}_{args.batch}_{args.seed}.json").open(
            "x"
        ) as f:
            f.write(json.dumps(entry, allow_nan=False, indent=2) + "\n")
        for k, item in entry["statistics"].items():
            print(index, k, item["parameters"], item["guidance"], flush=True)


if __name__ == "__main__":
    main()
