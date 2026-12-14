"""Audit opacity loss derivatives in pixel space on the same recorded roundtrips."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from compare import folder

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))
from transparent import TEST, TRUSTED, zones

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "gradients"
SEED = 1235


def pair(
    name: str, source: torch.Tensor, predicted: torch.Tensor, canvas: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed [B,4,H,W] native layers and [B,3,1,1] canvas to signed [B,3,H,W] auxiliary images."""
    alpha = (source[:, 3:] + 1) / 2
    if name == "rga":
        return (
            torch.cat([source[:, :2] * alpha, source[:, 3:]], 1),
            torch.cat([predicted[:, :2] * alpha, predicted[:, 3:]], 1),
        )
    if name == "aaa":
        return source[:, 3:].expand(-1, 3, -1, -1), predicted[:, 3:].expand(-1, 3, -1, -1)
    if name == "composite":
        estimate = (predicted[:, 3:] + 1) / 2
        return source[:, :3] * alpha + canvas * (1 - alpha), predicted[
            :, :3
        ] * estimate + canvas * (1 - estimate)
    raise ValueError(name)


def aggregate(gradient: torch.Tensor, residual: torch.Tensor, region: torch.Tensor) -> dict:
    """[B,1,H,W] auxiliary derivative in L1 units, signed error and bool region to scalar diagnostics."""
    selected = gradient[region]
    error = residual[region]
    wrong = error != 0
    projection = (error[wrong] * selected[wrong]).sum() / error[wrong].abs().sum()
    return dict(
        pixels=len(error),
        nonzero=int(wrong.sum()),
        mean_abs=float(selected.abs().mean()),
        rms=float(selected.square().mean().sqrt()),
        p50=float(selected.abs().median()),
        p95=float(selected.abs().kthvalue(max(1, round(0.95 * len(selected)))).values),
        projection=float(projection),
        moves_inward=float((selected[wrong] * error[wrong] > 0).float().mean()),
        reverses_combined=float((selected[wrong] * error[wrong].sign() < -1).float().mean()),
    )


def audit(name: str, examples: int, gram: float) -> dict:
    """Estimate per-field loss balance, before backpropagation through the decoder."""
    if not 2 <= examples <= 48:
        raise ValueError(examples)
    experiment = load_run(PHASE / "runs" / "run_0002.py")
    run = sys.modules[type(experiment).__module__]
    run.GRAM = gram
    vgg = _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    pixels = np.load(TEST / "rgba.npy", mmap_mode="c")
    metadata = json.loads((TEST / "manifest.json").read_text())
    kinds = np.asarray([r["kind"] for r in metadata["assets"]])
    rng = np.random.default_rng(SEED)
    ids = np.concatenate(
        [rng.choice(np.flatnonzero(kinds == key), examples, replace=False) for key in TRUSTED]
    )
    views = np.arange(len(ids)) % 2
    predictions = np.load(folder(name) / "roundtrips.npy", mmap_mode="c").reshape(pixels.shape)
    source = torch.from_numpy(pixels[ids, views]).permute(0, 3, 1, 2).float() / 127.5 - 1
    predicted = torch.from_numpy(predictions[ids, views]).permute(0, 3, 1, 2).float() / 127.5 - 1
    original = (source[:, 3:] + 1) / 2
    residual = predicted[:, 3:] - source[:, 3:]
    areas = zones(original)
    regions = dict(
        all=torch.ones_like(areas["edge"]),
        edge=areas["edge"],
        empty=areas["empty"] & ~areas["edge"],
        partial=areas["partial"],
    )
    canvas = torch.rand((len(ids), 3, 1, 1), generator=torch.Generator().manual_seed(SEED)) * 2 - 1
    report = dict(
        name=name,
        indices=ids.tolist(),
        views=views.tolist(),
        seed=SEED,
        weight=run.AUX_WEIGHT,
        diagnostics={},
    )
    for mode in ("rga", "aaa", "composite"):
        gradients = []
        objectives = []
        for x, y, bg in zip(source.split(2), predicted.split(2), canvas.split(2), strict=True):
            y = y.detach().requires_grad_(True)
            reference, generated = pair(mode, x, y, bg)
            objective = run.distance_vgg(vgg, generated, reference) * run.AUX_WEIGHT
            gradients.append(torch.autograd.grad(objective, y)[0][:, 3:] * (2 * len(y) * 256 * 256))
            objectives.append(float(objective.detach()))
        gradient = torch.cat(gradients)
        values = {region: aggregate(gradient, residual, mask) for region, mask in regions.items()}
        values["mean_objective"] = float(np.mean(objectives))
        report["diagnostics"][mode] = values
        for key in ("edge", "empty"):
            print(
                name,
                mode,
                key,
                *[
                    f"{k}={values[key][k]:.4g}"
                    for k in (
                        "mean_abs",
                        "p50",
                        "p95",
                        "projection",
                        "moves_inward",
                        "reverses_combined",
                    )
                ],
                flush=True,
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--examples", type=int, default=12)
    parser.add_argument("--gram", type=float, default=2.4)
    args = parser.parse_args()
    record = audit(args.name, args.examples, args.gram)
    record["gram"] = args.gram
    suffix = f"-gram{args.gram:g}" if args.gram != 2.4 else ""
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{args.name}-{args.examples}{suffix}.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
