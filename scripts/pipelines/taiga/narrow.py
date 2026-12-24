"""Narrow a portable Taiga Low decoder by fitting nested channel subsets on clean training means."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.pipelines.taiga.channels import features, layers, narrowed, second_moment, select

sys.path.insert(0, str(Path(__file__).parent))
from adapt import description, digest, restore, training_file
from initialize import OUTPUT, Trainable, construct, write


@torch.no_grad()
def fit(
    teacher: Trainable,
    info: dict,
    means: np.ndarray,
    stage: str,
    widths: list[int],
    *,
    count: int = 512,
    check: int = 64,
    ridge: float = 1e-5,
    indices: list[int] | None = None,
) -> dict[int, tuple[Trainable, dict]]:
    """Refit the following convolution and test on disjoint training rows.

    args:
        means: normalized floating [N,C,h,w] training means for complete frames
        stage: one of width, branch, middle or fine
        widths: candidate surviving channel counts for that stage
        indices: optional ordered subset of screened training rows
    returns:
        each decoder consuming [B,C,h,w] and its portable description, including RGB error
    """
    if info["effort"] != "low" or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("Use a Low model with positive ridge")
    stride = info["space"]["stride"]
    cells = 256 // stride
    if means.ndim != 4 or means.shape[1] != info["space"]["channels"] or means.dtype.kind != "f":
        raise ValueError("Expected floating NCHW training means")
    height, width = means.shape[2:]
    if min(height, width) < cells or height * stride % 16 or width * stride % 16:
        raise ValueError("Use complete frames aligned to 16 pixels and at least 256²")
    rows = list(range(count + check)) if indices is None else indices[: count + check]
    if (
        min(count, check) < 1
        or len(set(rows)) != count + check
        or min(rows) < 0
        or max(rows) >= len(means)
    ):
        raise ValueError("Supply enough distinct training rows")
    teacher = teacher.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    length = len(teacher.coarse) if stage == "branch" else 1
    if not length:
        raise ValueError("No residual branch in this decoder")
    names = [layers(teacher, stage, index)[1] for index in range(length)]
    layer = teacher.get_submodule(names[0])
    if (
        not widths
        or min(widths) < 1
        or max(widths) >= layer.in_channels
        or len(set(widths)) != len(widths)
    ):
        raise ValueError((widths, layer.in_channels))
    top, left = (height - cells) // 2, (width - cells) // 2
    signature = hashlib.sha256()
    moments = {}
    students = {}
    errors = {c: [] for c in widths}
    for begin, end in [(0, count), (count, count + check)]:
        for start in range(begin, end, 8):
            inputs = means[rows[start : min(start + 8, end)]]
            frame = torch.from_numpy(inputs).float().contiguous(memory_format=torch.channels_last)
            if not frame.isfinite().all():
                raise ValueError("Non-finite native training means")
            crop = frame[:, :, top : top + cells, left : left + cells].contiguous(
                memory_format=torch.channels_last
            )
            if not begin:
                signature.update(inputs.tobytes())
                for index, name in enumerate(names):
                    update = second_moment(features(teacher, stage, frame, crop, index))
                    if name in moments:
                        moments[name].add_(update)
                    else:
                        moments[name] = update
            else:
                expected = teacher.local(crop, teacher.context(frame))
                for channels, (model, _) in students.items():
                    predicted = model.local(crop, model.context(frame))
                    errors[channels].append((predicted - expected).square().mean((1, 2, 3)))
        if not begin:
            solutions = [
                select(teacher.get_submodule(name), moments[name], widths, ridge) for name in names
            ]
            for channels in widths:
                state = teacher.state_dict()
                selected = []
                error = 0.0
                for index, solution in enumerate(solutions):
                    projection = solution[channels]
                    state = narrowed(teacher, stage, projection, index, state)
                    selected.append(projection.channels.tolist())
                    error += projection.error
                settings = info["network"] | {stage: channels}
                changes = dict(
                    stage=stage,
                    layer=names if stage == "branch" else names[0],
                    count=count,
                    check=check,
                    ridge=ridge,
                    kept=selected if stage == "branch" else selected[0],
                    error=error,
                    fit_sha256=signature.hexdigest(),
                    sites=int(moments[names[0]][-1, -1]),
                )
                updated = info | dict(
                    network=settings, fit=dict(previous=info["fit"], pruning=changes)
                )
                student = construct(updated).to(memory_format=torch.channels_last)
                student.load_state_dict(state, strict=True)
                students[channels] = (student, updated)
    for channels, (_, settings) in students.items():
        rms = 127.5 * torch.cat(errors[channels]).mean().sqrt().item()
        if not math.isfinite(rms):
            raise ValueError("Invalid RGB check")
        settings["fit"]["pruning"]["rms_levels"] = rms
    return students


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument(
        "--native",
        type=Path,
        required=True,
        help="Screened native training means under data/training",
    )
    parser.add_argument("--stage", choices=("width", "branch", "middle", "fine"), required=True)
    parser.add_argument("--keep", nargs="+", type=int, required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--check", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(8)
    means = np.load(training_file(str(args.native.absolute())), mmap_mode="r", allow_pickle=False)
    candidates = fit(
        restore(args.initial),
        description(args.initial),
        means,
        args.stage,
        args.keep,
        count=args.count,
        check=args.check,
    )
    for channels, (model, info) in candidates.items():
        info["fit"]["parent_sha256"] = digest(args.initial)
        key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
        path = OUTPUT / f"taiga_low_{args.stage}_{channels}_{key[:16]}.safetensors"
        write(model, path, info)
        print(path, info["fit"]["pruning"]["rms_levels"])


if __name__ == "__main__":
    main()
