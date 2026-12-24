"""Replace the last two or three preview stages with one subpixel projection."""

import argparse
import hashlib
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from photos import RGB, TAIGA

FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "alignment"


def vectors(middle: Tensor, image: Tensor, scale: int) -> Tensor:
    """[B,D,h,w] neighborhoods and signed RGB [B,3,sh,sw] to [N,9D+1+3s²] for scale s."""
    sampled = functional.unfold(middle, 3, padding=1, stride=3)
    target = functional.pixel_unshuffle(image, scale)[:, :, ::3, ::3].flatten(2)
    values = torch.cat((sampled, torch.ones_like(sampled[:, :1]), target), 1)
    return values.transpose(1, 2).flatten(0, 1).double()


@torch.inference_mode()
def fit(number: int, count: int, check: int, ridge: float, scale: int = 4) -> dict:
    """Use a screened slice of the first 4KLSDB training shard and a separate diagnostic slice."""
    if count % 8 or check % 8 or min(count, check) < 8 or ridge <= 0 or scale not in (4, 8):
        raise ValueError((count, check, ridge))
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    parent = plan.output() / "checkpoints" / "model.safetensors"
    with parent.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    model = plan.build(initialize=False).eval()
    model.load_state_dict(load_file(parent))
    if model.direct:
        raise ValueError("Use a progressive parent")
    model.to(memory_format=torch.channels_last)
    projection = model.upsample[3 if scale == 4 else 0]
    size = projection.in_channels * 9 + 1
    outputs = 3 * scale**2
    sums = torch.zeros(size + outputs, size + outputs, dtype=torch.float64)
    pairs = json.loads((TAIGA / "index.json").read_text())[: count + check]
    if len(pairs) != count + check or {row[0] for row in pairs} != {0}:
        raise ValueError("Select fewer images in the first training shard")
    codes = np.load(TAIGA / f"{plan.source}_000.npy", mmap_mode="r")
    targets = np.load(RGB / "000.npy", mmap_mode="r")
    errors = []
    buffer = []

    def observe(layer: nn.Module, arguments: tuple[Tensor, ...]) -> None:
        """Keep [B,D,H/s,W/s] activations before the stages selected for replacement."""
        buffer.append(arguments[0])

    hook = projection.register_forward_pre_hook(observe)
    left = 384 // model.stride
    right = 640 // model.stride
    result = {}
    try:
        for index in range(0, len(pairs), 8):
            items = [row for _, row in pairs[index : index + 8]]
            frame = (
                torch.from_numpy(codes[items]).float().contiguous(memory_format=torch.channels_last)
            )
            crop = frame[:, :, left:right, left:right].contiguous(memory_format=torch.channels_last)
            output = model(crop, frame)
            middle = buffer.pop()
            if index < count:
                values = vectors(middle, output, scale)
                sums.addmm_(values.T, values)
                if index + 8 == count:
                    matrix = sums / sums[size - 1, size - 1]
                    penalty = torch.eye(size, dtype=torch.float64) * ridge
                    penalty[-1, -1] = 0
                    solution = torch.linalg.solve(
                        matrix[:size, :size] + penalty, matrix[:size, size:]
                    )
                    result = dict(
                        weight=solution[:-1].T.reshape(outputs, -1, 3, 3).float().contiguous(),
                        bias=solution[-1].float().contiguous(),
                    )
            else:
                candidate = functional.pixel_shuffle(
                    functional.conv2d(middle, **result, padding=1), scale
                )
                reference = (
                    torch.from_numpy(targets[items, 384:640, 384:640]).permute(0, 3, 1, 2).float()
                    / 127.5
                    - 1
                )
                errors.append(
                    torch.stack(
                        [
                            (x - y).square().mean((1, 2, 3))
                            for x, y in [
                                (candidate, output),
                                (output, reference),
                                (candidate, reference),
                            ]
                        ]
                    )
                )
    finally:
        hook.remove()
    deviations = torch.cat(errors, 1).mean(1).sqrt() * 127.5
    metrics = dict(
        parent=number,
        scale=scale,
        parent_sha256=digest,
        source=plan.source,
        count=count,
        check=check,
        ridge=ridge,
        distillation_rms=float(deviations[0]),
        parent_rms=float(deviations[1]),
        direct_rms=float(deviations[2]),
    )
    FOLDER.mkdir(exist_ok=True, parents=True)
    prefix = "preview" if scale == 4 else "packed"
    file = FOLDER / f"{prefix}_{number:04d}_{count}.safetensors"
    save_file(result, file, metadata=dict(parent_sha256=digest, description=json.dumps(metrics)))
    file.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=int, nargs="+")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--scale", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    torch.set_num_threads(6)
    for number in args.runs:
        print(fit(number, args.count, args.check, args.ridge, args.scale), flush=True)


if __name__ == "__main__":
    main()
