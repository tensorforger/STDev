"""Measure label-free transfer to KVAE from independent 256² crops at VAE checkpoints."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
from teacher_subspace import (
    DESTINATION,
    EVALUATION,
    load_images,
    patches,
    projection_scores,
    write_json,
)

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "subspace_checkpoints"


def regress(
    codes: torch.Tensor, raw: torch.Tensor, held: torch.Tensor, transform: torch.Tensor
) -> dict:
    """Predict KVAE [160,32,32,32] raw means from matching student means, using [160] holdout mask and [32,32] training projection."""
    x, y = patches(codes[~held], 1), patches(raw[~held], 1)
    mean_x, mean_y = x.mean(0), y.mean(0)
    x = x - mean_x
    y = y - mean_y
    gram = x.T @ x / len(x)
    matrix = torch.linalg.solve(gram + 1e-5 * gram.diag().diag(), x.T @ y / len(x))
    true = patches(raw[held], 1) - mean_y
    residual = true - (patches(codes[held], 1) - mean_x) @ matrix
    covariance = true.T @ true
    errors = dict(estimate=residual.T @ residual)
    results = {}
    for key, directions in [
        ("raw", torch.eye(32, dtype=torch.float64)),
        ("white", transform),
        ("first16", transform[:, :16]),
        ("last16", transform[:, 16:]),
    ]:
        results[key] = projection_scores(directions, covariance, errors)["estimate"]
    return results


def states(name: str, minutes: list[int], report_only: bool) -> None:
    calibration = torch.load(DESTINATION, weights_only=True, map_location="cpu")
    cache = torch.load(EVALUATION, weights_only=True, map_location="cpu")
    indices = np.linspace(0, 49690, 162).round().astype(int)[1:-1]
    held = cache["held"]
    assert (
        indices.tolist() == cache["rows"] and indices[~held.numpy()].tolist() == calibration["rows"]
    )
    raw = cache["raw"]
    transform = calibration["pixels"].double()
    teacher = hashlib.sha256(raw.numpy().tobytes() + transform.numpy().tobytes()).hexdigest()
    if name in ("flux2", "kvae"):
        from calibrate_ar09_teacher import encode

        path = OUT / name / "000.json"
        if path.exists() or report_only:
            row = json.loads(path.read_text())
            assert row["teacher"] == teacher
        else:
            start = time.monotonic()
            if name == "kvae":
                codes = raw
            else:
                images = (load_images("4klsdb", 162, 256)[1:-1] * 2 - 1).contiguous(
                    memory_format=torch.channels_last
                )
                codes = encode(name, images)
            row = regress(codes, raw, held, transform)
            if name == "kvae":
                assert min(row.values()) > 0.999999
            row.update(teacher=teacher, weights=name, seconds=time.monotonic() - start)
            write_json(path, row)
        print(
            name,
            0,
            *(round(row[k], 5) for k in ("raw", "white", "first16", "last16", "seconds")),
            flush=True,
        )
        return
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    module = sys.modules[type(run).__module__]
    duration = module.SECONDS // 60
    assert duration in (30, 120) and max(minutes) <= duration
    root = research_run_directory("ar09_vae", f"run_{name}") / "checkpoints"
    images = None
    for minute in minutes:
        start = time.monotonic()
        weights = root / ("model.pt" if minute == duration else f"minute_{minute:02d}.pt")
        with weights.open("rb") as file:
            signature = hashlib.file_digest(file, "sha256").hexdigest()
        path = OUT / name / f"{minute:03d}.json"
        if path.exists() or report_only:
            row = json.loads(path.read_text())
            assert row["weights"] == signature and row["teacher"] == teacher
        else:
            if images is None:
                images = (load_images("4klsdb", 162, 256)[1:-1] * 2 - 1).contiguous(
                    memory_format=torch.channels_last
                )
            model = run.build()
            model.load_state_dict(
                torch.load(weights, weights_only=True, map_location="cpu", mmap=True),
                strict=True,
                assign=True,
            )
            del model.decoder
            model.eval().to(memory_format=torch.channels_last)
            codes = torch.cat([model.posterior(batch)[0] for batch in images.split(4)])
            assert codes.shape == raw.shape and codes.isfinite().all()
            row = regress(codes, raw, held, transform)
            row.update(teacher=teacher, weights=signature, seconds=time.monotonic() - start)
            write_json(path, row)
            del model
        print(
            name,
            minute,
            *(round(row[k], 5) for k in ("raw", "white", "first16", "last16", "seconds")),
            flush=True,
        )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--minutes", nargs="+", type=int, default=[30, 60, 90, 120])
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    print("model minute raw_R2 whitened_R2 first16_R2 last16_R2 seconds")
    for name in args.models:
        states(name, args.minutes, args.report_only)


if __name__ == "__main__":
    main()
