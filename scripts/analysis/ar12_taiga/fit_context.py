"""Initialize the H3 context path of the larger conditional decoder using paired training codes."""

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, TRAINING_RUNS_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from photos import TAIGA

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment"
TEACHER = TRAINING_RUNS_DIRECTORY / "ayvae_flux_v1_quality" / "final.safetensors"
PREFIX = "source_encoder.input_conv."


def features(codes: Tensor, stride: int = 3) -> Tensor:
    """Normalized native [B,C,h,w] to sampled 3×3 vectors [N,9*C] as FP32."""
    return (
        functional.unfold(codes.float(), 3, padding=1, stride=stride).transpose(1, 2).flatten(0, 1)
    )


@torch.inference_mode()
def calibrate(count: int, check: int, ridge: float) -> dict:
    """Accumulate double-precision normal equations for a new first convolution."""
    rows = json.loads((TAIGA / "index.json").read_text())[: count + check]
    if len(rows) != count + check or count < 16 or check < 1 or ridge <= 0:
        raise ValueError((count, check, ridge))
    with safe_open(TEACHER, framework="pt") as file:
        weight = file.get_tensor(PREFIX + "weight").float().flatten(1)
        bias = file.get_tensor(PREFIX + "bias").float()
    inputs = 24 * 9 + 1
    matrix = torch.zeros(inputs, inputs + len(bias), dtype=torch.float64)
    cache = {}

    def batch(name: str, first: int, last: int) -> Tensor:
        """Return a [B,C,h,w] batch of FP32 normalized means for training photos."""
        values = []
        for shard, index in rows[first:last]:
            path = TAIGA / f"{name}_{shard:03d}.npy"
            if path not in cache:
                cache[path] = np.load(path, mmap_mode="r")
            values.append(cache[path][index])
        return torch.from_numpy(np.stack(values)).float()

    def pairs(start: int, end: int) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield sampled H3 vectors [N,217] and reference hidden features [N,640] in FP64."""
        for first in range(start, end, 8):
            last = min(first + 8, end)
            native = features(batch("h3", first, last))
            source = features(functional.pixel_unshuffle(batch("flux", first, last), 2))
            x = functional.pad(native, (0, 1), value=1.0).double()
            y = functional.linear(source, weight, bias).double()
            yield x, y

    for x, y in pairs(0, count):
        matrix.addmm_(x.T, torch.cat((x, y), dim=1))
    normalized = matrix / matrix[-1, inputs - 1]
    penalty = torch.eye(inputs, dtype=torch.float64) * ridge
    penalty[-1, -1] = 0
    solution = torch.linalg.solve(normalized[:, :inputs] + penalty, normalized[:, inputs:])
    mean = normalized[-1, inputs:]
    stats = torch.zeros(4, dtype=torch.float64)
    for x, y in pairs(count, count + check):
        output = x @ solution
        centered = y - mean
        stats += torch.stack(
            (
                (output - y).square().sum(),
                centered.square().sum(),
                (output - mean).square().sum(),
                y.new_tensor(y.numel()),
            )
        )
    values = {
        "weight": solution[:-1].T.reshape(len(bias), 24, 3, 3).float().contiguous(),
        "bias": solution[-1].float().contiguous(),
    }
    with TEACHER.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    result = dict(
        calibration=count,
        check=check,
        ridge=ridge,
        teacher_sha256=sha,
        index_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        rmse=float((stats[0] / stats[3]).sqrt()),
        r2=float(1 - stats[0] / stats[1]),
        relative_std=float((stats[2] / stats[1]).sqrt()),
    )
    if not torch.isfinite(solution).all() or not 0 < result["r2"] < 1:
        raise ValueError(result)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    stem = OUTPUT / f"h3_large_context_{count}"
    save_file(values, stem.with_suffix(".safetensors"), metadata={"teacher_sha256": sha})
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=1e-5)
    args = parser.parse_args()
    torch.set_num_threads(12)
    print(json.dumps(calibrate(args.count, args.check, args.ridge)))


if __name__ == "__main__":
    main()
