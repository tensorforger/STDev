"""Measure repeating RGB errors, separating the four-, eight- and sixteen-pixel grids."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from stdev.pipelines.ayvae.pretrain.config import AXIS
from stdev.pipelines.ayvae.pretrain.selection import FOCUS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import PRIMARY, ROOT, boot, limits, save_table


def patterns(directory: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Fold RGB errors onto the same 16-pixel origin across arbitrary Axis inspection centers."""
    aligned = []
    squared_error = []
    seen = []
    names = []
    for path in sorted(directory.glob("batch_*.npz")):
        with np.load(path) as chunk:
            if names:
                np.testing.assert_array_equal(names, chunk["names"])
            names = list(chunk["names"])
            for idx, rgb in zip(chunk["indices"], chunk["crops"], strict=True):
                _, x, y = FOCUS[idx]
                target = cv2.imread(str(AXIS / "ground_truth" / f"{idx:04d}.png"))[
                    y - 128 : y + 128, x - 128 : x + 128, ::-1
                ]
                error = rgb.astype(np.float32) - target[None]
                pooled = error.reshape(len(error), 16, 16, 16, 16, 3).mean((1, 3), dtype=np.float64)
                mse = np.mean(error**2, axis=(1, 2, 3), dtype=np.float64)
                reported = chunk["results"][
                    list(chunk["indices"]).index(idx), :, list(chunk["columns"]).index("crop_psnr")
                ]
                np.testing.assert_allclose(
                    10 * np.log10(255**2 / mse), reported, rtol=0, atol=2.0e-5
                )
                squared_error.append(mse)
                aligned.append(np.roll(pooled, (y, x), axis=(1, 2)))
                seen.append(idx)
    assert seen == list(FOCUS)
    return names, np.stack(aligned), np.stack(squared_error)


def component(maps: np.ndarray, side: int) -> np.ndarray:
    """Remove the pattern that already repeats at half the requested period."""
    count, edits = maps.shape[:2]
    k = 16 // side
    coarse = maps.reshape(count, edits, k, side, k, side, 3).mean((2, 4))
    cells = coarse.reshape(count, edits, 2, side // 2, 2, side // 2, 3)
    return (cells - cells.mean((2, 4), keepdims=True)).reshape(coarse.shape)


def held_out_template(signal: np.ndarray, squared_error: np.ndarray, rows: list[dict]) -> None:
    """Subtract the mean eight-pixel error from the other images, then try it four pixels off phase."""
    template = (signal.sum(0) - signal) / (len(signal) - 1)
    for label, correction in [("aligned", template), ("shifted", np.roll(template, 4, axis=2))]:
        reduction = np.mean(correction * (2 * signal - correction), axis=(2, 3, 4))
        corrected = squared_error - reduction
        assert (corrected > 0).all()
        gain = 10 * np.log10(squared_error / corrected)
        for j, row in enumerate(rows):
            row.update(
                {
                    "crop_mse": squared_error[:, j].mean(),
                    "crop_psnr": (10 * np.log10(255**2 / squared_error[:, j])).mean(),
                    label + "_mse_reduction": reduction[:, j].mean(),
                    label + "_gain_db": gain[:, j].mean(),
                    label + "_improved": int((gain[:, j] > 0).sum()),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    destination = ROOT / ("preview" if args.preview else "tables")
    names, errors, squared_error = patterns(PRIMARY / "rollout")
    assert len(names) == 41
    for key in ("branches", "groups"):
        folder = PRIMARY / ("rollout_" + key)
        if (args.preview or key == "groups") and not (folder / "batch_28.npz").exists():
            continue
        other, more, extra_mse = patterns(folder)
        for i, name in enumerate(other):
            if name in names:
                np.testing.assert_array_equal(extra_mse[:, i], squared_error[:, names.index(name)])
                np.testing.assert_array_equal(more[:, i], errors[:, names.index(name)])
            else:
                names.append(name)
                squared_error = np.concatenate([squared_error, extra_mse[:, i : i + 1]], axis=1)
                errors = np.concatenate([errors, more[:, i : i + 1]], axis=1)
    rows = [dict(name=str(n)) for n in names]
    resampled = boot(len(errors))
    total = 0
    for side in (2, 4, 8, 16):
        signal = component(errors, side)
        if side == 8:
            held_out_template(signal, squared_error, rows)
        total = total + np.tile(signal, (1, 1, 16 // side, 16 // side, 1))
        per_image = np.sqrt(np.mean(signal**2, axis=(2, 3, 4)))
        coherent = np.sqrt(np.mean(signal.mean(0) ** 2, axis=(1, 2, 3)))
        change = per_image - per_image[:, [0]]
        low, high = limits(change, resampled)
        for j, row in enumerate(rows):
            row.update(
                {
                    f"period{side}_coherent": coherent[j],
                    f"period{side}_rms": per_image[:, j].mean(),
                    f"period{side}_delta": change[:, j].mean(),
                    f"period{side}_low": low[j],
                    f"period{side}_high": high[j],
                }
            )
    np.testing.assert_allclose(total, errors - errors.mean((2, 3), keepdims=True), atol=1e-9)
    save_table(destination / "grid.csv", rows)
    np.savez_compressed(
        destination.parent / ("preview_grid.npz" if args.preview else "grid.npz"),
        names=names,
        errors=errors,
        squared_error=squared_error,
    )
    print("Verified decomposition of", len(rows), "conditions at 30 aligned Axis positions")


if __name__ == "__main__":
    main()
