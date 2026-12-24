"""Measure a transferred Low decoder on the reserved part of its training calibration array."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.direct import Direct
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/pipelines/taiga"))
from adapt import description, restore
from direct_transfer import affine_targets, batches, match_affine
from initialize import Trainable


def scores(x: Tensor, target: Tensor) -> Tensor:
    """Per-image dB and mean color error for nominal unit RGB NCHW [N,3,H,W] pairs."""
    error = x.clamp(0, 1) - target
    mse = error.square().mean((1, 2, 3)).clamp_min(1e-12)
    return torch.stack([-10 * mse.log10(), error.mean((2, 3)).abs().mean(1) * 255], dim=1)


def screen(child: Direct, parent: Direct, data: list[np.ndarray], count: int, end: int) -> dict:
    """Compare six ridge fits on the subsequent center crops without optimizing on RGB."""
    if (count, end) != (512, 576):
        raise ValueError("The original comparison uses 512 fit rows and 64 checking rows")
    targets = [
        affine_targets(child, parent, x, y)
        for x, y in batches(*data[:2], 0, count, torch.device("cpu"))
    ]
    features, full, offset = [torch.cat(z) for z in zip(*targets, strict=True)]
    models = {"base": child}
    for label, correction in [("bias", offset), ("both", full)]:
        for penalty in (0.001, 0.02, 0.5):
            current = copy.deepcopy(child)
            match_affine(current.context.project[2], features, correction, penalty)
            models[f"{label}_{penalty}"] = current
    values = {name: [] for name in models}
    region = slice(256 // child.stride, 768 // child.stride)
    for start in range(count, end, 4):
        x = torch.tensor(data[0][start : start + 4], dtype=torch.float32)
        cropped = x[:, :, region, region].contiguous(memory_format=torch.channels_last)
        pixels = torch.tensor(data[2][start : start + 4, 320:704, 320:704], dtype=torch.float32)
        for name, model in models.items():
            rgb = model.local(cropped, model.context(x)) * 0.5 + 0.5
            values[name].append(scores(rgb[:, :, 64:-64, 64:-64], pixels.movedim(-1, 1) / 255))
    summary = {}
    for name, checks in values.items():
        row = torch.cat(checks).mean(0)
        summary[name] = dict(psnr=float(row[0]), color_bias=float(row[1]))
    return summary


@torch.inference_mode()
def check(path: Path, package: Path, next_rows: int = 0, calibrate: bool = False) -> dict:
    """Compare direct transfer with the donor and with the local stem acting alone."""
    root = TRAINING_DATA_DIRECTORY
    pool = root / "taiga_4klsdb_20k"
    child = restore(path).eval()
    info = description(path)
    fit = info["fit"]
    if not isinstance(child, Trainable) or child.kind != "preview":
        raise ValueError("Use a transferred preview")
    with package.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != fit["decoder_sha256"]:
            raise ValueError("Wrong donor package")
    parent = TaigaDecoder(package, device="cpu", dtype=torch.float32).model
    if parent.source != fit["donor"] or parent.source == child.source:
        raise ValueError(fit)
    child.to(memory_format=torch.channels_last)
    parent.to(memory_format=torch.channels_last)
    data = [
        np.load(p, mmap_mode="r")
        for p in (
            pool / f"{child.source}_000.npy",
            pool / f"{parent.source}_000.npy",
            root / "rgb_4klsdb_20k/000.npy",
        )
    ]
    count = fit["fit_count"]
    begin = count + fit["check_count"] if next_rows else count
    end = begin + (next_rows or fit["check_count"])
    if next_rows < 0 or any(end > len(a) for a in data):
        raise ValueError("Stay within the screened first shard")
    indices = set(tuple(item) for item in json.loads((pool / "index.json").read_bytes()))
    if any((0, i) not in indices for i in range(end)):
        raise ValueError("Unscreened training images")
    h = hashlib.sha256()
    for item in data[:2]:
        h.update(np.ascontiguousarray(item[:count]))
    if h.hexdigest() != fit["fit_sha256"]:
        raise ValueError("Calibration arrays changed")
    if calibrate:
        if next_rows or fit.get("match_features"):
            raise ValueError("Screen only the base transfer, on the diagnostic rows")
        return screen(child, parent, data, count, end)
    values = dict(donor=[], stem=[], transferred=[], donor_affine=[])
    for start in range(begin, end, 2):
        x, y, target = [
            torch.tensor(a[start : min(start + 2, end)], dtype=torch.float32) for a in data
        ]
        target = target.movedim(-1, 1) / 255
        x = x.contiguous(memory_format=torch.channels_last)
        y = y.contiguous(memory_format=torch.channels_last)
        learned = child.context(x)
        donor = parent.context(y)
        values["donor"].append(scores(parent.decode(y), target))
        for name, descriptor in [
            ("stem", torch.zeros_like(learned)),
            ("transferred", learned),
            ("donor_affine", donor),
        ]:
            rgb = child.local(x, descriptor) * 0.5 + 0.5
            values[name].append(scores(rgb, target))
            if start == begin and name == "transferred":
                torch.testing.assert_close(rgb, child.decode(x))
    combined = {k: torch.cat(v).double() for k, v in values.items()}
    if not all(torch.isfinite(v).all() for v in combined.values()):
        raise ValueError("Invalid RGB estimates")
    rows = {
        name: dict(
            psnr=float(v[:, 0].mean()),
            color_bias=float(v[:, 1].mean()),
            wins=int((v[:, 0] > combined["stem"][:, 0]).sum()),
        )
        for name, v in combined.items()
    }
    return dict(source=child.source, start=begin, end=end, scores=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--next-rows", type=int, default=0)
    parser.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    print(
        json.dumps(
            check(args.initial, args.package, args.next_rows, args.screen),
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
