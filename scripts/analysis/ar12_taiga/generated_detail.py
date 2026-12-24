"""Measure texture on exactly the same smooth regions of a generated frame and its control."""

from pathlib import Path

import cv2
import numpy as np

CELL = 16


def patches(image: np.ndarray) -> np.ndarray:
    """Convert HWC RGB in byte units to [rows,columns,16,16,3] float cells."""
    h, w, c = image.shape
    if h % CELL or w % CELL or c != 3:
        raise ValueError(image.shape)
    return (
        image.astype(np.float32, copy=False)
        .reshape(h // CELL, CELL, w // CELL, CELL, c)
        .swapaxes(1, 2)
    )


def smooth(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Common set of [rows,columns] booleans for two stock RGB cell arrays."""
    return (first.var((2, 3)).mean(-1) < 36) & (second.var((2, 3)).mean(-1) < 36)


def gradients(cells: np.ndarray) -> np.ndarray:
    """RMS of first differences in each RGB cell, pooling axes and color channels."""
    horizontal = np.diff(cells, axis=3)
    vertical = np.diff(cells, axis=2)
    return np.sqrt(
        (np.square(horizontal).mean((2, 3, 4)) + np.square(vertical).mean((2, 3, 4))) / 2
    )


def alternating(cells: np.ndarray) -> np.ndarray:
    """Return signed diagonal checker amplitude [rows,columns,3] in RGB byte levels per cell."""
    row = cells[:, :, ::2] - cells[:, :, 1::2]
    return (row[:, :, :, ::2] - row[:, :, :, 1::2]).mean((2, 3)) / 4


def rms(values: np.ndarray) -> float:
    """Return a single RMS over all supplied cells."""
    return float(np.sqrt(np.square(values).mean(dtype=np.float64)))


def locate(mask: np.ndarray, values: np.ndarray) -> dict | None:
    """Locate the strongest positive change in the masked cells, in full image coordinates."""
    score = np.where(mask, values, 0)
    if score.max() <= 0:
        return None
    y, x = np.unravel_index(score.argmax(), mask.shape)
    return dict(
        x=int(x * CELL + CELL // 2), y=int(y * CELL + CELL // 2), magnitude=float(score[y, x])
    )


def compare(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> dict:
    """Compare two grids of aligned RGB cells on a fixed [rows,columns] smooth mask."""
    if not mask.any():
        return dict(smooth_cells=0)
    stock = gradients(reference)
    current = gradients(candidate)
    phase = alternating(candidate)
    ref_phase = alternating(reference)
    diff = phase - ref_phase
    return dict(
        smooth_cells=int(mask.sum()),
        stock_edges=rms(stock[mask]),
        smooth_edges=rms(current[mask]),
        stock_alternating=rms(ref_phase[mask]),
        smooth_alternating=rms(phase[mask]),
        residual_alternating=rms(diff[mask]),
        texture=locate(mask, current - stock),
        checker=locate(mask, np.sqrt(np.square(diff).mean(-1))),
    )


def measure(folder: Path, report: dict) -> None:
    """Augment a copy of the published ledger from its lossless PNGs without changing raw results."""

    def read(key: str) -> np.ndarray:
        image = cv2.imread(str(folder / (key + ".png")), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(key)
        return patches(image[:, :, ::-1])

    generated, control = read("stock"), read("stock_mean")
    mask = smooth(generated, control)
    for level, effort in report["efforts"].items():
        first, second = read(level), read(level + "_mean")
        effort["direct"].update(compare(generated, first, mask))
        effort["control"].update(compare(control, second, mask))
        if "repeat" in effort and mask.any():
            repeated = read(level + "_repeat")
            effort["repeat"].update(compare(first, repeated, mask))
            phase = alternating(generated)[mask]
            a = alternating(first)[mask] - phase
            b = alternating(repeated)[mask] - phase
            effort["repeat"]["pattern_agreement"] = float(np.mean(a * b, dtype=np.float64)) / max(
                rms(a) * rms(b), 1e-12
            )
