"""Distinguish a redundant opacity code from hard-to-read within-cell detail."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from robustness import CATEGORIES, corpus, pixels, posterior

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "code_structure"
PHASE = RESEARCH_DIRECTORY / "ar10_rgba"


def coordinates(alpha: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] opacity to a row of 64 scalar intensities per 8×8 cell."""
    return functional.pixel_unshuffle(alpha, 8).permute(0, 2, 3, 1).reshape(-1, 64).contiguous()


def independent(model: nn.Module, alpha: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] opacity in [0,1] to raw independent code means [B,K,H/8,W/8]."""
    codec = model.alpha
    module = sys.modules[type(model).__module__]
    inputs = (alpha * 2 - 1).to(next(model.parameters()).dtype)
    if callable(getattr(codec, "encode", None)):
        return codec.encode(inputs)[0]
    base = None
    if hasattr(module, "coarse_opacity"):
        base = module.coarse_opacity(inputs)
        inputs = (inputs.float() - module.smooth_opacity(base)).to(inputs.dtype)
    features = codec.stem(inputs)
    for stage in codec.down:
        features = stage(features)
    means = codec.to_code(features).chunk(2, dim=1)[0].float()
    if base is not None:
        means = torch.cat((means[:, :4] + base, means[:, 4:]), dim=1)
    return means


def features(codes: torch.Tensor, neighborhood: int) -> torch.Tensor:
    """[B,C,h,w] latent maps to one row of C×N² features per cell."""
    if neighborhood == 1:
        return codes.permute(0, 2, 3, 1).reshape(-1, codes.size(1)).contiguous()
    padded = functional.pad(codes, (1, 1, 1, 1), mode="replicate")
    return functional.unfold(padded, 3).transpose(1, 2).reshape(-1, codes.size(1) * 9).contiguous()


def spectrum(values: torch.Tensor, mask: torch.Tensor) -> dict:
    """Participation ratio of a [cells,C] matrix selected by a [cells] bool mask."""
    chosen = values[mask].double()
    spread, center = torch.std_mean(chosen, 0)
    standardized = (chosen - center) / spread.clamp(min=1e-8)
    gram = (standardized.T @ standardized) / (len(chosen) - 1)
    eigen = torch.linalg.eigvalsh(gram).flip(0).clamp(min=0)
    return dict(
        n=len(chosen),
        fraction=(eigen / eigen.sum()).tolist(),
        effective=float(eigen.sum().square() / eigen.square().sum()),
    )


def evaluate(prediction: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor) -> dict:
    """Compare unconstrained [N,64] linear predictions on selected [N] held-out cells."""
    pred = prediction[mask].double()
    real = truth[mask].double()
    error = pred - real
    target = real.mean(1)
    bias = error.mean(1)
    details = real - target[:, None]
    return dict(
        cells=len(pred),
        alpha_r2=float(1 - error.square().mean() / real.var(correction=0)),
        mean_r2=float(1 - bias.square().mean() / target.var(correction=0)),
        detail_r2=float(1 - (error - bias[:, None]).square().sum() / details.square().sum()),
        clipped_mae=float((pred.clamp(0, 1) - real).abs().mean()),
    )


def fit(
    train: torch.Tensor,
    target: torch.Tensor,
    test: torch.Tensor,
    actual: torch.Tensor,
    labels: np.ndarray,
) -> dict:
    """Fit affine ridge decoders from [B,C,32,32] to [B×1024,64] opacities, testing disjoint subjects."""
    result = {}
    variable = target.amax(1) - target.amin(1) > 8 / 255
    matrix = features(train, 1)
    result["all"] = spectrum(matrix, torch.ones_like(variable))
    result["variable"] = spectrum(matrix, variable)
    native = torch.from_numpy(np.isin(labels, CATEGORIES[:4])).repeat_interleave(1024)
    photo = torch.from_numpy(np.isin(labels, ("fur", "aim_transparent"))).repeat_interleave(1024)
    spread, center = torch.std_mean(train, (0, 2, 3), keepdim=True)
    spread = spread.clamp_min(1e-8)
    for width in (1, 3):
        x = features((train - center) / spread, width).double()
        y = target.double()
        mean = x.mean(0)
        average = y.mean(0)
        x -= mean
        gram = x.T @ x
        gram.diagonal().add_(1e-5 * len(x))
        weights = torch.linalg.solve(gram, x.T @ (y - average))
        del x
        z = features((test - center) / spread, width).double()
        predicted = (z - mean) @ weights + average
        result[str(width)] = dict(
            native=evaluate(predicted, actual, native), photo=evaluate(predicted, actual, photo)
        )
    return result


@torch.inference_mode()
def measure(name: str, device: str, side_only: bool) -> None:
    run = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(run).__module__]
    model = run.load(device=device, dtype=torch.float32 if device == "cpu" else torch.bfloat16)
    calibration, samples, labels = corpus(False)
    train = pixels(calibration, device)
    test = pixels(samples, device)
    report = dict(name=name, side_only=side_only, device=device, parts={})
    if side_only:
        assert config.SPLIT and config.ENCODER_FLOW == "none"
        piece = test[:1, :, :64, :64].contiguous()
        expected = posterior(model, piece, 1)[0][:, 32:]
        torch.testing.assert_close(independent(model, piece[:, 3:]), expected, rtol=0, atol=1e-4)
        coded = [
            torch.cat([independent(model, b[:, 3:]) for b in x.split(16)]).cpu()
            for x in (train, test)
        ]
        parts = {"extra": slice(None)}
    else:
        coded = [posterior(model, x, 8)[0].cpu() for x in (train, test)]
        parts = {"first32": slice(0, 32)}
        if coded[0].size(1) > 32:
            parts.update(extra=slice(32, None), combined=slice(None))
    target, truth = [coordinates(x[:, 3:].cpu()) for x in (train, test)]
    for label, part in parts.items():
        values = fit(coded[0][:, part], target, coded[1][:, part], truth, labels)
        report["parts"][label] = values
        print(
            name,
            label,
            "rank(all/var)",
            *[round(values[key]["effective"], 2) for key in ("all", "variable")],
            "held-out R²(mean,detail) center then 3×3",
            *[
                round(values[key]["native"][metric], 5)
                for key in ("1", "3")
                for metric in ("mean_r2", "detail_r2")
            ],
            flush=True,
        )
    OUT.mkdir(exist_ok=True, parents=True)
    suffix = "-side" if side_only else ""
    (OUT / f"{name}-{device}{suffix}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--side-only", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        measure(name, args.device, args.side_only)


if __name__ == "__main__":
    main()
