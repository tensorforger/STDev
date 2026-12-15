"""Fit low-cost one- and two-call readouts to paired 30-step teacher trajectories on training crops."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from calibrate_sampler import COUNT, FOLDER, PHASE, SEED, filename, images

DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "readout"
TRAIN = 12
RIDGE = 0.002


def full_directory(parent: str, source: str, checkpoint: str) -> Path:
    """Keep calibration and evaluation tied to an individual teacher and source."""
    if not parent.isdecimal() or len(parent) != 4 or source not in ("low", "flux", "qwen"):
        raise ValueError((parent, source))
    if checkpoint not in ("model", "minute_05", "minute_15"):
        raise ValueError(checkpoint)
    suffix = "" if checkpoint == "model" else f"_{checkpoint}"
    return DESTINATION / f"full_{parent}_{source}{suffix}"


def regress(
    values: torch.Tensor, target: torch.Tensor, method: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit [B,32*N,H,W] features to [B,32,H,W] outputs. Return [32,32*N,K,K] coefficients and [32] bias."""
    count = values.shape[1] // 32
    width = 3 if method == "spatial" else 1
    if method == "scalar":
        design = values.unflatten(1, (count, 32)).movedim(1, -1).reshape(-1, count).double()
        solution = torch.linalg.solve(
            design.T @ design, design.T @ target.flatten().double()
        ).float()
        return (torch.eye(32)[:, None, :] * solution[None, :, None]).reshape(
            32, -1, 1, 1
        ), torch.zeros(32)
    if method == "diagonal":
        design = values.unflatten(1, (count, 32)).permute(2, 0, 3, 4, 1).reshape(32, -1, count)
        rhs = target.transpose(0, 1).reshape(32, -1, 1)
    else:
        columns = functional.unfold(values, kernel_size=width, padding=width // 2)
        design = columns.transpose(1, 2).reshape(-1, values.shape[1] * width**2)
        rhs = target.movedim(1, -1).reshape(-1, 32)
    design = functional.pad(design, (0, 1), value=1).double()
    gram = design.transpose(-1, -2) @ design
    cross = design.transpose(-1, -2) @ rhs.double()
    gram.diagonal(dim1=-2, dim2=-1).add_(RIDGE * gram.diagonal(dim1=-2, dim2=-1).mean())
    solution = torch.linalg.solve(gram, cross).float()
    if method == "diagonal":
        weight = torch.eye(32)[:, None, :] * solution[:, :-1]
        return weight.reshape(32, -1, 1, 1), solution[:, -1, 0].contiguous()
    return solution[:-1].T.reshape(32, -1, width, width).contiguous(), solution[-1].contiguous()


def score(prediction: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Score paired [2N,32,H,W] standardized residuals against a reference with matched Gaussian draws."""
    left = prediction[::2] - prediction[1::2]
    right = reference[::2] - reference[1::2]
    return dict(
        mse=float((prediction - reference).square().mean()),
        spread=float(left.norm() / right.norm()),
        correlation=float((left * right).sum() / left.norm() / right.norm()),
    )


def project(values: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Apply [32,C,K,K] and [32] to [B,C,H,W] to predict [B,32,H,W] residuals."""
    return functional.conv2d(values, weight, bias, padding=weight.shape[2] // 2)


@torch.no_grad()
def fit(grid: list[float]) -> None:
    start = time.monotonic()
    run = load_run(RESEARCH_DIRECTORY / PHASE / "runs" / "run_0000.py")
    module = sys.modules[run.get_name()]
    checkpoint = run.directory() / "checkpoints" / "model.safetensors"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    reference_path = FOLDER / (filename(30, 2, 0, 1) + ".safetensors")
    metadata = json.loads(reference_path.with_suffix(".json").read_text())
    assert metadata["sha256"] == digest and metadata["seed"] == SEED and metadata["images"] == COUNT
    reference = load_file(reference_path)["residual"].flatten(0, 1)
    source, base, _ = images(COUNT, 16, SEED)
    source = source.repeat_interleave(2, 0)
    base = base.repeat_interleave(2, 0)
    noise = torch.randn(base.shape, generator=torch.Generator().manual_seed(SEED + 1))
    model = module.Network(module.DEPTH)
    model.load_state_dict(load_file(checkpoint))
    model.eval()
    features = torch.cat([model.source_encoder(batch) for batch in source.split(4)])

    def velocity(inputs: torch.Tensor, time_value: float) -> torch.Tensor:
        """CPU [2N,32,32,32] residuals at a specified time to matching velocities."""
        return torch.cat(
            [
                model.velocity(batch, torch.full((len(batch),), float(time_value)), encoded, anchor)
                for batch, encoded, anchor in zip(inputs.split(4), features.split(4), base.split(4))
            ]
        )

    first = velocity(noise, 1.0)
    initial_seconds = time.monotonic() - start
    DESTINATION.mkdir(exist_ok=True, parents=True)
    records = []
    split = 2 * TRAIN
    for sigma in [0.0] + grid:
        setup = time.monotonic()
        values = [noise, first]
        if sigma:
            values.append(velocity(noise + (sigma - 1.0) * first, sigma))
        features_to_fit = torch.cat(values, dim=1)
        network_seconds = time.monotonic() - setup
        for method in ("scalar", "diagonal", "dense", "spatial"):
            timestamp = time.monotonic()
            weight, bias = regress(features_to_fit[:split], reference[:split], method)
            result = project(features_to_fit, weight, bias)
            label = f"{method}_{sigma:g}"
            record = dict(
                label=label,
                teacher=digest,
                sigma=sigma,
                calls=len(values) - 1,
                method=method,
                parameters=weight.numel() + bias.numel(),
                train=score(result[:split], reference[:split]),
                validation=score(result[split:], reference[split:]),
                readout_seconds=time.monotonic() - timestamp,
                network_seconds=network_seconds,
                initial_seconds=initial_seconds,
                reference_seconds=metadata["seconds"],
            )
            print(label, record["validation"], flush=True)
            records.append(record)
            save_file(dict(weight=weight, bias=bias), DESTINATION / f"{label}.safetensors")
            (DESTINATION / f"{label}.json").write_text(json.dumps(record, indent=2))
    (DESTINATION / "summary.json").write_text(
        json.dumps(dict(records=records, seconds=time.monotonic() - start), indent=2)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--grid", nargs="+", type=float, default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    )
    arguments = parser.parse_args()
    if any(not 0 < x < 1 for x in arguments.grid):
        raise ValueError(arguments.grid)
    fit(arguments.grid)


if __name__ == "__main__":
    main()
