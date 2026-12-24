"""Shorten a portable Low decoder with a training-only regression before RGB fine-tuning."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar12_taiga"))
from adapt import description, digest, restore, training_file
from compact_v1 import target_layer
from fit_compact import products, solve, target
from initialize import OUTPUT, Trainable, construct, write
from swift_v2 import copy_prefix


def smaller(
    info: dict, scale: int | None, depth: int | None, skip: bool, middle: int | None
) -> dict:
    """Choose a single readout or depth change so the retained projections stay meaningful."""
    settings = info["network"]
    if info["effort"] != "low" or settings["kind"] != "preview":
        raise ValueError("Use a progressive or previously shortened Low adaptation")
    if (scale is None) == (depth is None):
        raise ValueError("Choose one of scale and depth")
    if scale:
        if scale not in (4, 8) or settings.get("direct") or settings.get("packed") or skip:
            raise ValueError("Replace only the progressive head, leaving the trunk unchanged")
        changed = settings | dict(packed=scale == 8, direct=scale == 4, fine_depth=0)
        if scale == 8:
            changed["mid_depth"] = 0
    else:
        if (
            not 0 <= depth <= settings["depth"]
            or (depth == settings["depth"] and not skip)
            or settings.get("skip_trunk")
        ):
            raise ValueError("Shorten an existing residual stack or its trunk")
        changed = settings | dict(depth=depth, skip_trunk=skip)
    if middle is not None:
        if scale != 4 or middle < settings["middle"]:
            raise ValueError("An expanded middle is supported with the 4× replacement")
        changed["middle"] = middle
    return info | dict(network=changed)


def gather(
    teacher: Trainable,
    student: Trainable,
    frame: Tensor,
    crop: Tensor,
    scale: int | None,
    skip: bool,
) -> Tensor:
    """Full and central [B,C,h,w] normalized codes to the FP64 joint moment matrix [D,D]."""
    shared = teacher.context(frame)
    if scale is None:
        features = teacher.project(crop, shared)
        before = functional.silu(student.coarse(features))
        return products(before, target(teacher, features, skip))
    hidden, modulation = teacher.features(crop, shared)
    pixels = teacher.finish(hidden, modulation)
    before = hidden if scale == 8 else teacher.detail(teacher.upsample[:3](hidden))
    return products(before, functional.pixel_unshuffle(pixels, scale))


@torch.no_grad()
def compress(
    teacher: Trainable,
    info: dict,
    means: np.ndarray,
    *,
    scale: int | None = None,
    depth: int | None = None,
    skip: bool = False,
    middle: int | None = None,
    count: int = 512,
    check: int = 64,
    ridge: float = 1e-6,
) -> tuple[Trainable, dict]:
    """Fit the first changed projection and check RGB on a disjoint slice of training rows.

    args:
        means: floating normalized native training codes [N,C,h,w] for complete frames
        count: leading rows used to estimate the linear maps
        check: following rows used only to compare student and parent
    returns:
        student: trainable decoder consuming the same [B,C,h,w] codes
        configuration: portable settings, calibration digest and RMS error in RGB levels
    """
    if (
        min(count, check) < 1
        or count + check > len(means)
        or not math.isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError("Invalid calibration or validation sizes")
    stride = info["space"]["stride"]
    cells = 256 // stride
    if means.ndim != 4 or means.shape[1] != info["space"]["channels"] or means.dtype.kind != "f":
        raise ValueError("Use full native floating means in NCHW")
    height, width = means.shape[-2:]
    if min(height, width) < cells or (height * stride) % 16 or (width * stride) % 16:
        raise ValueError(
            "Supply complete training frames of at least 256² and aligned to 16 pixels"
        )
    new = smaller(info, scale, depth, skip, middle)
    student = construct(new).to(memory_format=torch.channels_last)
    teacher = teacher.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    name = "head.0" if scale else target_layer(new["network"])
    old = teacher.state_dict()
    for key, tensor in student.state_dict().items():
        if key.startswith(name + "."):
            continue
        copy_prefix(tensor, old[key])
    layer = student.get_submodule(name)
    fitted = layer
    if middle and middle != info["network"]["middle"]:
        fitted = torch.nn.Conv2d(info["network"]["middle"], layer.out_channels, 3, padding=1)
    rows, cols = (height - cells) // 2, (width - cells) // 2
    signature = hashlib.sha256()
    errors = []
    for first, stop in ((0, count), (count, count + check)):
        matrix = None
        for index in range(first, stop, 8):
            source = np.array(means[index : min(index + 8, stop)], copy=True, order="C")
            frame = torch.from_numpy(source).float().contiguous(memory_format=torch.channels_last)
            if not frame.isfinite().all():
                raise ValueError("Invalid native codes")
            crop = frame[:, :, rows : rows + cells, cols : cols + cells].contiguous(
                memory_format=torch.channels_last
            )
            if first == 0:
                signature.update(source.tobytes())
                batch = gather(teacher, student, frame, crop, scale, skip)
                matrix = batch if matrix is None else matrix.add_(batch)
            else:
                shared = teacher.context(frame)
                delta = teacher.local(crop, shared) - student.local(crop, shared)
                errors.append(delta.square().mean((1, 2, 3)))
        if first == 0:
            projection = solve(matrix, fitted, ridge)
            copy_prefix(layer.weight, projection["weight"])
            layer.bias.copy_(projection["bias"])
    rms = 127.5 * torch.cat(errors).mean().sqrt().item()
    if not math.isfinite(rms):
        raise ValueError("Failed to fit preview")
    result = dict(
        rms_levels=rms,
        count=count,
        check=check,
        ridge=ridge,
        fit_sha256=signature.hexdigest(),
        layer=name,
    )
    new["fit"] = dict(previous=info["fit"], projection=result)
    return student, new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument(
        "--native",
        type=Path,
        required=True,
        help="Screened NCHW training means under data/training",
    )
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--scale", type=int, choices=(4, 8))
    kind.add_argument("--depth", type=int)
    parser.add_argument("--skip-trunk", action="store_true")
    parser.add_argument("--middle", type=int)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--seed", type=int, default=82241)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    path = training_file(str(args.native.absolute()))
    means = np.load(path, mmap_mode="r", allow_pickle=False)
    info = description(args.initial)
    model, updated = compress(
        restore(args.initial),
        info,
        means,
        scale=args.scale,
        depth=args.depth,
        skip=args.skip_trunk,
        middle=args.middle,
        count=args.count,
        check=args.check,
    )
    updated["fit"]["parent_sha256"] = digest(args.initial)
    updated["seed"] = args.seed
    key = hashlib.sha256(json.dumps(updated, sort_keys=True).encode()).hexdigest()
    destination = OUTPUT / f"taiga_compressed_low_{key[:16]}.safetensors"
    write(model, destination, updated)
    print(json.dumps(updated["fit"]["projection"], sort_keys=True))
    print(destination)


if __name__ == "__main__":
    main()
