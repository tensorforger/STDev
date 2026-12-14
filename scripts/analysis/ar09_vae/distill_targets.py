"""Separate changes along the photo–teacher RGB difference from other student errors."""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from distill_curve import N
from distill_eval import BASE, ROOT, SUITE, verify
from response_controls import digest, directory, read, write_json


def projection(original: float, student: float, teacher: float) -> dict:
    """Use three mean squared byte errors to decompose a change from the reference render."""
    along = (original + teacher - student) / (2 * original)
    residual = teacher - along**2 * original
    assert residual >= 0
    np.testing.assert_allclose(residual + (1 - along) ** 2 * original, student, rtol=1e-8)
    return dict(
        teacher_error=original**0.5,
        photo_rmse=student**0.5,
        teacher_rmse=teacher**0.5,
        coefficient=along,
        other_rmse=residual**0.5,
    )


def crops(name: str, stage: str, original: float) -> dict:
    """Recover the pooled projection on 32 held-out FP32 decoder crops from three distances."""
    row = read(ROOT / "curves" / f"{name}_{stage}.json")
    assert row["count"] == len(row["sample_psnr"]) == N
    assert row["hash"] == digest(directory(name) / "checkpoints" / (stage + ".pt"))
    photo_mse = 255**2 * np.mean(10.0 ** (-0.1 * np.asarray(row["sample_psnr"])))
    return projection(original, float(photo_mse), row["clean_rmse"] ** 2)


def saved(name: str, i: int) -> np.ndarray:
    """Return one lossless [1024,1024,3] RGB reconstruction on the 0–255 scale in FP32."""
    with Image.open(directory(name) / "benchmark" / "images" / f"{i:04d}.png") as file:
        assert file.size == (1024, 1024) and file.mode == "RGB"
        return np.asarray(file, dtype=np.float32)


def energy(array: np.ndarray) -> float:
    """Mean squared RGB value over one [H,W,3] array in byte units."""
    return float(np.mean(array**2, dtype=np.float64))


def analyze(names: list[str], half: bool) -> None:
    """Check full-image residual projections independently on the official bf16 PNGs."""
    assert BASE not in names and len(names) == len(set(names))
    truth = np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="r")
    per_image = {
        name: read(directory(name) / "benchmark" / "per_image.json") for name in (BASE, *names)
    }
    samples = [f"{i:04d}" for i in range(N)]
    assert all(v["sample_names"][:N] == samples for v in per_image.values())
    original = []
    core = []
    measurements = {name: [] for name in names}
    for i in range(N):
        teacher = saved(BASE, i)
        direction = truth[i] - teacher
        original.append(energy(direction))
        core.append(energy(direction[384:640, 384:640]))
        for name in names:
            result = saved(name, i)
            change = result - teacher
            projection_dot = np.mean(change * direction, dtype=np.float64)
            measurements[name].append((energy(result - truth[i]), energy(change), projection_dot))
    np.testing.assert_allclose(np.asarray(original) / 255**2, per_image[BASE]["mse"][:N], atol=1e-9)
    for name in names:
        rows = np.array(measurements[name])
        np.testing.assert_allclose(rows[:, 0] / 255**2, per_image[name]["mse"][:N], atol=1e-9)
        photo, student, inner = rows.mean(0)
        full = projection(float(np.mean(original)), float(photo), float(student))
        np.testing.assert_allclose(inner / np.mean(original), full["coefficient"], atol=1e-9)
        checks = {
            stage: crops(name, stage, float(np.mean(core)))
            for stage in (["half", "model"] if half else ["model"])
        }
        result = dict(
            name=name,
            weights=verify(name),
            images=samples,
            full=full,
            observations=rows.tolist(),
            teacher_mse=original,
            crops=checks,
        )
        write_json(ROOT / "targets" / (name + ".json"), result)
        for stage, values in (("full", full), *checks.items()):
            print(
                name,
                stage,
                *[
                    round(values[k], 4)
                    for k in (
                        "teacher_error",
                        "photo_rmse",
                        "teacher_rmse",
                        "coefficient",
                        "other_rmse",
                    )
                ],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    analyze(args.names, args.half)
