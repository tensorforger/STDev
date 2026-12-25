"""Measure fine contrast, spatial placement and agreement with observed photographic detail."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional

from stdev.paths import BENCHMARK_DATA_DIRECTORY

SCALES = (1, 2, 4)


def contrast(prediction: Tensor, reference: Tensor) -> dict[str, Tensor]:
    """Return per-image local texture diagnostics in levels and mean cosine agreement.

    prediction, reference: matching [B,3,H,W] float RGB in byte levels, H,W divisible by 32.
    Each [B] value uses non-overlapping tiles of 32² original pixels. At each octave select
    busy and quiet quartiles per image by the reference only. Equal values keep raster order.
    """
    if reference.shape != prediction.shape or reference.ndim != 4 or reference.shape[1] != 3:
        raise ValueError((reference.shape, prediction.shape))
    if any(n % 32 for n in reference.shape[-2:]) or min(reference.shape[-2:]) < 64:
        raise ValueError(reference.shape)
    frames = torch.cat((prediction, reference), dim=0).float()
    red, green, blue = frames.unbind(1)
    luma = (0.299 * red + 0.587 * green + 0.114 * blue).unsqueeze(1)
    output = {}
    for scale in SCALES:
        if scale > 1:
            luma = functional.avg_pool2d(luma, 2)
        smooth = functional.avg_pool2d(functional.pad(luma, (1, 1, 1, 1), mode="reflect"), 3, 1)
        detail = luma - smooth
        width = 32 // scale
        rms = functional.avg_pool2d(detail.square(), width).flatten(1).sqrt()
        actual, target = rms.chunk(2)
        first, second = detail.chunk(2)
        cross = functional.avg_pool2d(first * second, width).flatten(1)
        ordered = target.argsort(dim=1, stable=True)
        count = ordered.shape[1] // 4
        prefix = f"texture_{scale}_"
        output[prefix + "mae"] = (actual - target).abs().mean(1)
        for mask, selected in (("busy", ordered[:, -count:]), ("quiet", ordered[:, :count])):
            value = actual.gather(1, selected)
            truth = target.gather(1, selected)
            output[prefix + mask] = value.mean(1)
            output[prefix + mask + "_truth"] = truth.mean(1)
            if mask == "busy":
                norm = value.norm(dim=1) * truth.norm(dim=1)
                output[prefix + "cosine"] = cross.gather(1, selected).sum(1) / norm.clamp_min(1e-8)
    return output


def saved(path: Path, indices: list[int]) -> dict:
    """Read a matched set of byte RGB examples and verify each against its per-image PSNR."""
    info = json.loads(path.read_text())
    root = BENCHMARK_DATA_DIRECTORY / info["dataset"]
    targets = np.load(root / "rgb.npy", mmap_mode="r")
    with safe_open(path.with_suffix(".safetensors"), framework="np") as handle:
        expected = handle.get_tensor("psnr")
    values = []
    for index in indices:
        name = path.with_suffix("") / f"{index:04d}.png"
        if not name.is_file():
            raise FileNotFoundError(name)
        image = cv2.imread(str(name), cv2.IMREAD_COLOR)[:, :, ::-1]
        truth = targets[index]
        error = (image.astype(np.float64) - truth) / 255
        measured = -10 * np.log10(max(1e-12, np.mean(error**2)))
        if not abs(measured - expected[index]) < 0.02:
            raise ValueError((name, measured, expected[index]))
        pair = torch.from_numpy(np.stack((image, truth))).movedim(3, 1).float()
        fields = contrast(pair[:1], pair[1:])
        values.append({k: v.item() for k, v in fields.items()})
    return {k: float(np.mean([r[k] for r in values])) for k in values[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=[0, 18, 107, 203, 323, 484, 500, 641, 713, 805, 902, 995],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sorted(set(args.indices)) != sorted(args.indices) or min(args.indices) < 0:
        raise ValueError(args.indices)
    cv2.setNumThreads(1)
    rows = {}
    for path in args.records:
        if path.stem in rows:
            raise ValueError(path)
        fields = saved(path, args.indices)
        rows[path.stem] = fields
        print(
            path.stem,
            *(
                f"{fields[k]:.4f}"
                for k in (
                    "texture_1_busy",
                    "texture_1_busy_truth",
                    "texture_1_cosine",
                    "texture_1_mae",
                )
            ),
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(dict(indices=args.indices, cases=rows), allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
