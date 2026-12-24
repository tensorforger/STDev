"""Find color or texture changes that recur in two smooth regions at the same coordinates."""

from itertools import permutations

import numpy as np

ORDER = tuple(permutations(range(3), 2))
DIRECTIONS = tuple("RGB"[a] + "−" + "RGB"[b] for a, b in ORDER)


def directed(field: np.ndarray) -> np.ndarray:
    """Map [rows,columns,3] signed chroma residuals to six ordered channel differences."""
    return np.stack([field[:, :, a] - field[:, :, b] for a, b in ORDER], axis=-1)


def maximum(left: dict, right: dict, mask: np.ndarray, level: str, metric: str) -> dict:
    """Maximize the smaller of the two *same-direction* changes over common smooth cells."""

    def change(fields: dict, suffix: str) -> np.ndarray:
        field = fields[f"{level}{suffix}_{metric}"]
        return directed(field) if metric == "chroma" else field

    a = change(left, "")
    b = change(right, "")
    if mask.shape != a.shape[:-1] or a.shape != b.shape or not mask.any():
        raise ValueError("Missing shared smooth region")
    scores = np.where(mask[:, :, None], np.minimum(a, b), -np.inf)
    index = np.unravel_index(int(scores.argmax()), scores.shape)
    y, x, channel = map(int, index)
    score = float(scores[index])
    output = dict(
        value=max(score, 0.0),
        x=16 * x + 8,
        y=16 * y + 8,
        direction=DIRECTIONS[channel] if metric == "chroma" else "increase",
        direct=[float(a[index]), float(b[index])],
        control=[float(change(c, "_mean")[index]) for c in (left, right)],
    )
    if level != "low":
        output["repeat"] = [float(change(c, "_repeat")[index]) for c in (left, right)]
    return output
