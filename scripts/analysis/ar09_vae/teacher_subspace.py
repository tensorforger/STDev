"""Compare how subsets of KVAE channels predict local RGB and image classes."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY
from stdev.vaes.kvae_image_3_0_vae import LATENTS_STD

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from calibrate_ar09_subspace import DESTINATION, EVALUATION, fit, load_images, patches, pixel_rows
from channel_probe import OUTPUT as PROBES
from channel_probe import accuracy, basis, invariant_scores, rotate, statistics
from common import cache_file, write_json
from teacher_context import OUTPUT as CONTEXT
from teacher_context import load
from transfer import linear_map, views

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "teacher_subspace.json"


def pixel_metrics(
    train: torch.Tensor,
    truth: torch.Tensor,
    test: torch.Tensor,
    target: torch.Tensor,
) -> dict:
    """Linear readout from [N,K] and [M,K] codes into [N,192] and [M,192] RGB patches on [-1,1]."""
    mean = train.mean(0)
    train = train - mean
    color = truth.mean(0)
    mapping = torch.linalg.solve(train.T @ train, train.T @ (truth - color))
    predicted = (test - mean) @ mapping + color
    residual = patches_without_mean(predicted)
    reference = patches_without_mean(target)
    return {
        "color_r2": float(
            1 - (target - predicted).square().sum() / (target - target.mean(0)).square().sum()
        ),
        "detail_r2": float(1 - (reference - residual).square().sum() / reference.square().sum()),
    }


def patches_without_mean(data: torch.Tensor) -> torch.Tensor:
    """Flattened RGB [N,192] to within-patch color difference [N,3,64]."""
    cells = data.view(len(data), 3, 64)
    return cells - cells.mean(2, keepdim=True)


def projection_scores(
    matrix: torch.Tensor, reference: torch.Tensor, residuals: dict[str, torch.Tensor]
) -> dict:
    """Score columns of [32,K] on validation covariance and residual covariances, each [32,32]."""
    variance = (matrix.T @ reference @ matrix).trace()
    return {
        name: float(1 - (matrix.T @ residual @ matrix).trace() / variance)
        for name, residual in residuals.items()
    }


def predictor_errors(
    train: torch.Tensor, test: torch.Tensor, students: tuple[str, ...]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Train pointwise maps to standardized teacher [N,32,16,16] codes, return validation covariances."""
    truth = test.movedim(1, -1).reshape(-1, 32).double()
    center = truth - truth.mean(0)
    reference = center.T @ center
    residuals = {}
    for student in students:
        x, y = views(student)
        predicted = linear_map(x, train, y)
        errors = truth - predicted.movedim(1, -1).reshape(-1, 32)
        residuals[student] = errors.T @ errors
    return reference, residuals


@torch.inference_mode()
def main() -> None:
    calibration = torch.load(DESTINATION, weights_only=True, map_location="cpu")
    cache = torch.load(EVALUATION, weights_only=True, map_location="cpu")
    indices = np.linspace(0, 49690, 162).round().astype(int)[1:-1]
    train = ~cache["held"]
    assert cache["rows"] == indices.tolist()
    assert calibration["rows"] == indices[train.numpy()].tolist()
    raw = cache["raw"]
    if (CONTEXT / "kvae" / "256.pt").exists():
        difference = raw[2::10].double() - load("kvae", 256)
        relative = difference.norm() / raw[2::10].norm()
        print("Context replay relative RMS", float(relative), "max", float(difference.abs().max()))
        assert relative < 1e-5 and difference.abs().max() < 1e-4
    images = 2 * load_images("4klsdb", 162, 256)[1:-1] - 1
    replay = fit(images[train], raw[train])
    for name in replay:
        torch.testing.assert_close(calibration[name], replay[name], atol=1e-5, rtol=1e-5)
    xtrain, xtest = patches(raw[train], 1), patches(raw[~train], 1)
    ytrain, ytest = pixel_rows(images[train]), pixel_rows(images[~train])
    basic = torch.load(cache_file("kvae"), weights_only=True, mmap=True, map_location="cpu")
    scale = basic["deviation"].flatten().double() * torch.tensor(LATENTS_STD, dtype=torch.float64)
    assert scale.shape == (32,)
    a, b = views("kvae")
    stats_train, stats_test = statistics(a), statistics(b)
    students = ("0123", "0127", "0089")
    target, residuals = predictor_errors(a, b, students)
    parent = json.loads((PROBES / "kvae.json").read_text())
    records = []
    print("basis channels class_pct rgb_r2 detail_r2", *students, flush=True)
    for mode in ("between", "residual", "pixels"):
        ordered = calibration[mode].double()
        for width in (32, 24, 16, 8, -8, -16, -24):
            part = ordered[:, :width] if width > 0 else ordered[:, width:]
            weighted = scale[:, None] * part
            train_stats = rotate(stats_train, weighted)
            test_stats = rotate(stats_test, weighted)
            transform = basis(train_stats)[0]
            scores = invariant_scores(rotate(train_stats, transform), rotate(test_stats, transform))
            top = accuracy(scores)
            if width == 32:
                assert top == parent["full"] and scores.argmax(1).tolist() == parent["predictions"]
            pixel = pixel_metrics(xtrain @ part, ytrain, xtest @ part, ytest)
            transfer = projection_scores(weighted, target, residuals)
            records.append(
                dict(basis=mode, channels=width, accuracy=top, **pixel, transfer=transfer)
            )
            print(
                mode,
                width,
                *(round(v, 4) for v in [top * 100, *pixel.values(), *transfer.values()]),
                flush=True,
            )
    write_json(OUTPUT, dict(teacher="kvae", models=list(students), results=records))


if __name__ == "__main__":
    main()
