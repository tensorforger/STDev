"""Measure how well real held-out assets survive changes to the overall layer opacity."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from companding import transform
from compare import folder
from robustness import CATEGORIES, RawMing, corpus, pixels
from width import digest

LEVELS = (1, 4, 8, 32, 128, 255)
PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "fades"


def metrics(actual: torch.Tensor, target: torch.Tensor, original: torch.Tensor) -> dict:
    """Compare [N,H,W] recovered, target and before-fade opacity in whole 8-bit levels."""
    assert actual.shape == target.shape == original.shape
    actual = actual.double().flatten(1)
    target = target.double().flatten(1)
    original = original.double().flatten(1)
    error = (actual - target).abs()
    signal = target.sum(1)
    eligible = signal > 0
    common = actual.minimum(target).sum(1)
    recovered = actual.sum(1)
    full = original >= 250
    mask = target > 0

    def mean(x: torch.Tensor, valid: torch.Tensor) -> float | None:
        """Mean of scalar [N] terms on the valid [N] foregrounds or None."""
        return float(x[valid].mean()) if bool(valid.any()) else None

    def fraction(x: torch.Tensor, region: torch.Tensor) -> float | None:
        """Average subject means of [N,HW] values over a same-shape boolean region."""
        count = region.sum(1)
        return mean((x * region).sum(1) / count.clamp_min(1), count > 0)

    return dict(
        count=len(actual),
        eligible=int(eligible.sum()),
        mae_bytes=float(error.mean()),
        visible_mae=fraction(error, mask),
        empty_mae=fraction(error, target == 0),
        removed=fraction((actual == 0).double(), mask),
        lost_core=fraction((actual == 0).double(), full & mask),
        recall=mean(common / signal.clamp_min(1), eligible),
        dice=mean(2 * common / (signal + recovered).clamp_min(1), eligible),
        total_recall=float(common.sum() / signal.sum().clamp_min(1)),
        pooled_dice=float(2 * common.sum() / (signal + recovered).sum().clamp_min(1)),
    )


def planes(x: torch.Tensor, level: int) -> torch.Tensor:
    """Original FP32 [N,4,H,W] in [0,1] to faded opacity [N,H,W] in whole 8-bit levels."""
    return ((x[:, 3] * 255).round() * level / 255).round()


def decode(
    model: nn.Module,
    kind: str,
    images: torch.Tensor,
    alpha: torch.Tensor,
    curve: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Straight unit RGB(A) [N,4,H,W], faded byte [N,H,W] to rounded decoded alpha [N,H,W]."""
    x = images.clone()
    x[:, 3] = alpha / 255
    if kind == "ming":
        assert curve == "plain"
        means = model.posterior((2 * x - 1).to(dtype))[0]
        recovered = model.decode(means.unsqueeze(2))[:, 3:]
    else:
        raw = (2 * x[:, 3:] - 1).to(dtype)
        gray = transform(raw, curve, False).to(dtype)
        means = model.alpha.encode(gray)[0]
        recon = model.alpha.decode(means.to(dtype).contiguous(memory_format=torch.channels_last))
        recovered = (transform(recon, curve, True) + 1) * 0.5
    return (recovered[:, 0].clamp(0, 1) * 255).round()


@torch.inference_mode()
def measure(name: str, device: str, curve: str, smoke: bool, count: int) -> None:
    assert re.fullmatch(r"[0-9]{4}|ming", name) and 1 <= count <= 32
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    _, held, groups = corpus(False)
    ids = np.concatenate([np.flatnonzero(groups == key)[:count] for key in CATEGORIES[:6]])
    values = held[ids]
    labels = groups[ids]
    batch = 8 if device == "cuda" else 4
    meta = json.loads((folder(name) / "metrics.json").read_text())["settings"]
    if name == "ming":
        from stdev.paths import RESEARCH_OUTPUTS_DIRECTORY

        baseline = (
            RESEARCH_OUTPUTS_DIRECTORY
            / "ar10_rgba"
            / "learnability"
            / "layers"
            / "910"
            / "ming"
            / "metrics.json"
        )
        meta["weights"] = json.loads(baseline.read_text())["weights"]
    settings = dict(
        name=name,
        weights=meta["weights"],
        levels=list(LEVELS),
        source=hashlib.sha256(values.tobytes()).hexdigest(),
        ids=ids.tolist(),
        device=device,
        dtype=str(dtype),
        curve=curve,
        hff=None,
        posterior="mean",
        smoke=smoke,
    )
    destination = DEV_DIRECTORY / "ar10_rgba" / "smoke_fades" if smoke else OUT
    destination.mkdir(exist_ok=True, parents=True)
    tag = f"{name}-{curve}-{device}-{count}"
    report = destination / (tag + ".json")
    if report.exists() and not smoke:
        assert json.loads(report.read_text())["settings"] == settings
        return
    if name == "ming":
        model = RawMing(device).eval()
        path = model.folder / "diffusion_pytorch_model.safetensors"
    else:
        run = load_run(PHASE / "runs" / f"run_{name}.py")
        model = run.load(device=device, dtype=dtype).eval()
        config = sys.modules[type(run).__module__]
        assert config.ENCODER_FLOW == config.DECODER_FLOW == "none" and config.SPLIT
        assert curve == "plain" or not hasattr(config, "CURVE")
        path = run.directory() / "checkpoints" / "model.pt"
    assert digest(path) == meta["weights"]
    images = pixels(values, device)
    before = planes(images, 255)
    examples = []
    record = dict(settings=settings, levels={})
    selections = {
        "native": np.isin(labels, CATEGORIES[:4]),
        "external": np.isin(labels, CATEGORIES[4:6]),
        **{k: labels == k for k in CATEGORIES[:6]},
    }
    previous = None
    for level in LEVELS:
        target = planes(images, level)
        actual = torch.cat(
            [
                decode(model, name, x, y, curve, dtype)
                for x, y in zip(images.split(batch), target.split(batch), strict=True)
            ]
        )
        if name != "ming" and level == 255 and curve == "plain":
            if device == "cuda":
                check = (
                    model.decode(model.encode(images[:batch]))[:, 3].clamp(0, 1).mul(255).round()
                )
                assert torch.equal(actual[:batch], check)
        examples.append(actual.byte().cpu().numpy())
        entry = {}
        for group, mask in selections.items():
            entry[group] = metrics(actual[mask], target[mask], before[mask])
            if previous is not None:
                entry[group]["decreased"] = float((actual[mask] < previous[mask]).float().mean())
                entry[group]["drop_bytes"] = float(
                    (previous[mask] - actual[mask]).clamp_min(0).mean()
                )
        previous = actual
        record["levels"][str(level)] = entry
        print(
            tag,
            level,
            *(
                round(entry["native"][key], 6) if entry["native"][key] is not None else "none"
                for key in ("dice", "recall", "lost_core", "visible_mae", "empty_mae")
            ),
            flush=True,
        )
    np.savez_compressed(destination / (tag + ".npz"), alpha=np.stack(examples), ids=ids)
    report.write_text(json.dumps(record, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--curves",
        nargs="+",
        default=["plain"],
        choices=("plain", "sine", "shoulder_125", "shoulder_03125"),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    for name in args.names:
        for curve in args.curves:
            measure(name, args.device, curve, args.smoke, 1 if args.smoke else args.count)


if __name__ == "__main__":
    main()
