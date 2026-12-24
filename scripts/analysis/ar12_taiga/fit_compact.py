"""Calibrate a shallower preview using only native means from the screened training pool."""

import argparse
import hashlib
import json
import sys
from dataclasses import replace

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from compact_v1 import DEFAULTS, Adapted, filename, retained, target_layer
from photos import RGB, TAIGA

FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "alignment"


def products(inputs: Tensor, target: Tensor) -> Tensor:
    """[B,D,h,w] activations and [B,K,h,w] preactivations to FP64 [9D+1+K,9D+1+K] joint sums."""
    values = functional.unfold(inputs, 3, padding=1, stride=3)
    outputs = target[:, :, ::3, ::3].flatten(2)
    matrix = (
        torch.cat([values, torch.ones_like(values[:, :1]), outputs], 1)
        .transpose(1, 2)
        .flatten(0, 1)
        .double()
    )
    return matrix.T @ matrix


def solve(matrix: Tensor, layer: nn.Conv2d, ridge: float) -> dict[str, Tensor]:
    """Joint FP64 sums [9D+1+K,9D+1+K] to a [K,D,3,3] FP32 kernel and [K] bias."""
    size = layer.in_channels * 9 + 1
    matrix = matrix / matrix[size - 1, size - 1]
    penalty = torch.eye(size, dtype=torch.float64) * ridge
    penalty[-1, -1] = 0
    solution = torch.linalg.solve(matrix[:size, :size] + penalty, matrix[:size, size:])
    return dict(
        weight=solution[:-1].T.reshape_as(layer.weight).float().contiguous(),
        bias=solution[-1].float().contiguous(),
    )


def target(model: Adapted, features: Tensor, skip: bool) -> Tensor:
    """[B,D,h,w] projected native code to the teacher's [B,K,h,w] response before shuffle or SiLU."""
    hidden = model.coarse(features)
    if not skip:
        return model.trunk[1](model.trunk[0](hidden))
    hidden = model.trunk(hidden)
    return model.head[0](hidden) if model.packed else model.upsample[0](hidden)


def errors(student: Tensor, teacher: Tensor, truth: Tensor) -> Tensor:
    """Signed [B,3,256,256] predictions and reference to [3,B] paired squared errors."""
    return torch.stack(
        [
            (x - y).square().mean((1, 2, 3))
            for x, y in [(student, teacher), (teacher, truth), (student, truth)]
        ]
    )


@torch.inference_mode()
def fit(number: int, depth: int, skip: bool, count: int, check: int, ridge: float) -> dict:
    """Calibrate on the central 256² training crops and test on disjoint rows of the first shard."""
    if count % 8 or check % 8 or min(count, check) < 8 or ridge <= 0:
        raise ValueError((count, check, ridge))
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    original = DEFAULTS | plan.network
    if (
        not 0 <= depth <= original["depth"]
        or plan.effort != "low"
        or original.get("skip_trunk")
        or (not skip and depth == original["depth"])
    ):
        raise ValueError((original, depth, skip))
    path = plan.output() / "checkpoints" / "model.safetensors"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    state = load_file(path)
    teacher = Adapted(plan.source, **original).eval()
    teacher.load_state_dict(state, strict=True)
    network = plan.network | dict(depth=depth, skip_trunk=skip)
    compact = replace(
        plan,
        number=9999,
        architecture="compact_v1",
        network=network,
        initial=number,
        options={"refit": count},
    )
    model = compact.build(False).eval()
    model.load_state_dict(retained(model, state), strict=True)
    teacher.to(memory_format=torch.channels_last)
    model.to(memory_format=torch.channels_last)
    name = target_layer(network)
    layer = model.get_submodule(name)
    outputs = layer.out_channels
    size = 9 * layer.in_channels + 1 + outputs
    matrix = torch.zeros(size, size, dtype=torch.float64)
    entries = json.loads((TAIGA / "index.json").read_text())[: count + check]
    if len(entries) != count + check or {s for s, _ in entries} != {0}:
        raise ValueError("Select fewer training rows")
    codes = np.load(TAIGA / f"{plan.source}_000.npy", mmap_mode="r")
    targets = np.load(RGB / "000.npy", mmap_mode="r")
    region = slice(384 // model.stride, 640 // model.stride)
    baseline, updated = [], []
    previous = {key: value.clone() for key, value in layer.state_dict().items()}
    for first in range(0, len(entries), 8):
        indices = [i for _, i in entries[first : first + 8]]
        frames = (
            torch.from_numpy(codes[indices]).float().contiguous(memory_format=torch.channels_last)
        )
        local = frames[:, :, region, region].contiguous(memory_format=torch.channels_last)
        shared = teacher.context(frames)
        if first < count:
            features = teacher.project(local, shared)
            inputs = functional.silu(model.coarse(features))
            matrix.add_(products(inputs, target(teacher, features, skip)))
            if first + 8 == count:
                projection = solve(matrix, layer, ridge)
        else:
            image = (
                torch.from_numpy(targets[indices, 384:640, 384:640]).permute(0, 3, 1, 2).float()
                / 127.5
                - 1
            )
            label = teacher.local(local, shared)
            layer.load_state_dict(previous)
            baseline.append(errors(model.local(local, shared), label, image))
            layer.load_state_dict(projection)
            updated.append(errors(model.local(local, shared), label, image))
    before, after = [
        (torch.cat(values, 1).mean(1).sqrt() * 127.5).tolist() for values in (baseline, updated)
    ]
    result = dict(
        parent=number,
        source=plan.source,
        depth=depth,
        skip_trunk=skip,
        count=count,
        check=check,
        ridge=ridge,
        layer=name,
        parent_sha256=digest,
        parameters=sum(p.numel() for p in model.parameters()),
        teacher_rms=before[1],
        before=before[0],
        after=after[0],
        image_before=before[2],
        image_after=after[2],
    )
    FOLDER.mkdir(parents=True, exist_ok=True)
    filename_out = FOLDER / filename(number, count, depth, skip)
    save_file(
        projection,
        filename_out,
        metadata=dict(parent_sha256=digest, layer=name, description=json.dumps(result)),
    )
    filename_out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    restored = compact.build().eval().to(memory_format=torch.channels_last)
    torch.testing.assert_close(
        restored.local(local, shared), model.local(local, shared), atol=0, rtol=0
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("numbers", type=int, nargs="+")
    parser.add_argument("--depth", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--skip", action="store_true")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for number in args.numbers:
        for depth in args.depth:
            print(fit(number, depth, args.skip, args.count, args.check, args.ridge), flush=True)


if __name__ == "__main__":
    main()
