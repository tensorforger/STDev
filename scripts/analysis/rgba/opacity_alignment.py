"""Audit movement away from the original projected grayscale means during alpha fine-tuning."""

import argparse
import hashlib
import json
import re
import sys

import torch
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))
from interface import MixedCrops

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "opacity_alignment"


def relative(measured: torch.Tensor, signal: torch.Tensor) -> dict:
    """Compare two [N,K,h,w] floating-point gradient fields by their directions and norms."""
    a, b = measured.flatten().double(), signal.flatten().double()
    return dict(
        relative=float(a.norm() / b.norm()), cosine=float(functional.cosine_similarity(a, b, 0))
    )


def movement(reference: torch.Tensor, means: torch.Tensor) -> dict:
    """[N,K,h,w] pretrained and adapted layer means to per-code drift diagnostics."""
    old = reference.movedim(1, -1).reshape(-1, reference.shape[1]).double()
    new = means.movedim(1, -1).reshape_as(old).double()
    x = old - old.mean(0)
    y = new - new.mean(0)
    prediction = x @ torch.linalg.lstsq(x, y).solution
    centered = float((y - x).norm() / x.norm())
    linear = float(1 - (prediction - y).square().sum() / y.square().sum())
    correlations = (x * y).sum(0) / (x.norm(dim=0) * y.norm(dim=0)).clamp_min(1e-12)
    return dict(
        mse=float((new - old).square().mean()),
        mean_shift=float((new.mean(0) - old.mean(0)).square().mean().sqrt()),
        centered_drift=centered,
        linear_fit_r2=linear,
        correlation=float(correlations.mean()),
        worst=float(correlations.min()),
    )


def measure(name: str, batches: int, side: int) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    task = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(task).__module__]
    assert config.PROJECTION and config.FROZEN and 0 < config.EXTRA < 32
    weights = task.directory() / "checkpoints" / "model.pt"
    with weights.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    model = task.load(device="cpu", dtype=torch.float32).eval().requires_grad_(False)
    basis = config.BASIS
    source = (
        TRAINING_DATA_DIRECTORY
        / ("ar10_gray_0133" if basis == "raw" else "ar10_gray_sensitivity_0133")
        / "basis.pt"
    )
    tables = torch.load(source, map_location="cpu", weights_only=True)
    ref = tables["raw"] if basis == "raw" else tables["metric"][basis]
    project = ref["basis"][: config.EXTRA].contiguous()
    generator = torch.Generator().manual_seed(76511)
    training = iter(MixedCrops(513, 4, 2))
    pieces = []
    start = (256 - side) // 2
    for _ in range(batches):
        values, _ = next(training)
        selected = values[:, start : start + side, start : start + side, 3]
        signed = torch.from_numpy(selected.copy())[:, None].float() / 127.5 - 1
        gray = config.to_gray(signed) if hasattr(config, "CURVE") else signed
        raw = model.rgb.posterior(
            gray.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        )[0]
        initial = functional.conv2d(raw, project[:, :, None, None])
        mean, logvar = model.alpha.encode(signed)
        mean = mean.detach().requires_grad_(True)
        epsilon = torch.randn((len(mean), 32, *mean.shape[2:]), generator=generator)[
            :, : config.EXTRA
        ]
        sample = mean + epsilon * (logvar * 0.5).exp()
        output = (
            model.alpha.gray(sample) if hasattr(config, "CURVE") else model.alpha.decode(sample)
        )
        l1 = (output - gray).abs().flatten(1).mean(1)
        divergence = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean((2, 3)).sum(1) / 32.0
        alignment = (mean - initial).square().flatten(1).mean(1)
        g1 = torch.autograd.grad(l1.sum(), mean)[0]
        g2 = torch.autograd.grad(alignment.sum(), mean)[0]
        g3 = torch.autograd.grad(divergence.sum(), mean)[0]
        pieces.append(
            dict(
                before=initial,
                after=mean.detach(),
                l1=l1.detach(),
                kl=divergence.detach(),
                error=alignment.detach(),
                g1=g1,
                g2=g2,
                g3=g3,
            )
        )
    records = {k: torch.cat([batch[k] for batch in pieces]) for k in pieces[0]}
    result = dict(
        name=name,
        weights=checksum,
        basis=basis,
        curve=getattr(config, "CURVE", None),
        batch=4,
        batches=batches,
        side=side,
        seed=513,
        posterior=76511,
        dtype="float32",
        groups={},
    )
    layers = torch.arange(len(records["l1"])) % 4 >= 2
    for label, valid in [("layers", layers), ("opaque", ~layers), ("all", torch.ones_like(layers))]:
        row = {key: value[valid] for key, value in records.items()}
        grad = row["g1"]
        stats = movement(row["before"], row["after"])
        stats.update(
            l1=float(row["l1"].mean()),
            anchor_loss=float(0.02 * row["error"].mean()),
            kl_loss=float(config.KL_WEIGHT * row["kl"].mean()),
            alpha_grad=float(grad.norm()),
            kl=relative(row["g3"] * config.KL_WEIGHT, grad),
            anchor=relative(row["g2"] * 0.02, grad),
        )
        result["groups"][label] = stats
        print(
            name,
            label,
            *(
                round(stats[key], 6)
                for key in (
                    "l1",
                    "kl_loss",
                    "anchor_loss",
                    "centered_drift",
                    "linear_fit_r2",
                    "correlation",
                )
            ),
            round(stats["anchor"]["relative"], 5),
            round(stats["anchor"]["cosine"], 5),
            flush=True,
        )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{name}-{batches}-{side}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--side", type=int, choices=(64, 128, 256), default=128)
    args = parser.parse_args()
    for name in args.names:
        measure(name, args.batches, args.side)


if __name__ == "__main__":
    main()
