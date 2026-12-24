"""Check the effects of block selection and folded gate gains on held-back training crops."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import MODELS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.depth import Sample, sample, select_blocks
from stdev.pipelines.taiga.gains import apply_gains, fit_gains
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).parent))
from check_readout import compare, load, pairs
from fit_depth import OUTPUT


@torch.no_grad()
def stats(model: Transport, batches: list[Sample], truth: Tensor, perceptual: nn.Module) -> dict:
    """Evaluate matched [B,32,32,32] latent predictions and signed [N,3,256,256] RGB."""
    errors = []
    scores = []
    scale = (model.std.float() * model.scale.float()).clamp_min(1e-8)
    for item, reference in zip(batches, truth.split(len(batches[0].base)), strict=True):
        output = model.sample(item.base, item.shared, item.noise)
        errors.append(((output - item.target) / scale).square().mean((1, 2, 3)))
        image = model.rgb(output.to(dtype=item.base.dtype, memory_format=torch.channels_last))
        scores.append(compare(image, reference, perceptual))
    values = torch.cat(scores, 0)
    if not values.isfinite().all():
        raise ValueError("Nonfinite decoder metrics")
    return dict(
        rms=torch.cat(errors).mean().sqrt().item(),
        psnr=values[:, 0].tolist(),
        lpips=values[:, 4].tolist(),
    )


def patterns(indices: list[int], total: int) -> dict[str, list[int]]:
    """Use prefixes and pairs of regular and shifted blocks sampled across the original depth."""
    depth = len(indices)
    locations = torch.linspace(0, total // 2 - 1, depth // 2).round().long().tolist()
    return dict(
        prefix=list(range(depth)),
        spaced=[i * 2 + j for i in locations for j in (0, 1)],
        matched=indices,
    )


def run(number: int, steps: int, choices: list[int]) -> None:
    cache = json.loads((OUTPUT / f"run_{number:04d}_16_32_256.json").read_bytes())
    spec = cache["settings"]
    torch.set_num_threads(spec["threads"])
    path = RESEARCH_OUTPUTS_DIRECTORY / f"ar12_taiga/run_{number:04d}/checkpoints/model.safetensors"
    raw = load_file(path)
    model = load(number, "model")
    if not isinstance(model, Transport) or model.native_skip:
        raise ValueError(number)
    total = len(model.predictor.blocks)
    fit = spec["fit"]
    truth, _, frames, _ = pairs(
        model.source, spec["start"], fit + spec["check"], torch.device("cpu")
    )
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    metric = _LPIPS(net="vgg").eval().requires_grad_(False)
    random = torch.Generator().manual_seed(spec["seed"])
    with torch.no_grad():
        training, tests = [
            [sample(model, x, spec["size"], random) for x in group.split(spec["batch"])]
            for group in (frames[:fit], frames[fit:])
        ]
    reference = stats(model, tests, truth[fit:], metric)
    assert reference["rms"] < 1e-6
    rows = []
    for requested in choices:
        saved = next(v for v in cache["records"] if len(v["indices"]) == requested)
        variants = patterns(saved["indices"], total)
        short = load(number, "model")
        short.predictor.blocks = short.predictor.blocks[:requested]
        for key, indices in variants.items():
            state = select_blocks(raw, indices)
            short.load_state_dict(state, strict=True)
            values = stats(short, tests, truth[fit:], metric)
            print(number, requested, key, values["rms"], flush=True)
            rows.append(dict(depth=requested, mode=key, indices=indices, **values))
            if key == "matched":
                if abs(values["rms"] - saved["check"]) > 1e-5:
                    raise ValueError((values["rms"], saved["check"]))
                gains = fit_gains(short, training, steps)
                short.load_state_dict(apply_gains(state, gains), strict=True)
                adjusted = stats(short, tests, truth[fit:], metric)
                print(number, requested, "adjusted", adjusted["rms"], flush=True)
                rows.append(
                    dict(depth=requested, mode="adjusted", indices=indices, gains=gains, **adjusted)
                )
    out = OUTPUT / f"gains_{number:04d}_{steps}.json"
    out.write_text(
        json.dumps(
            dict(settings=spec, steps=steps, reference=reference, rows=rows),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--depths", type=int, nargs="+", default=[12, 8])
    args = parser.parse_args()
    run(args.number, args.steps, args.depths)
