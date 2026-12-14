"""AR9 analytical DCT basis and a numerical reconstruction example."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.fft import dctn, idctn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

root = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae"
root.mkdir(exist_ok=True, parents=True)
dark = "#152532"
green = "#007562"
gray = "#435863"
fig = plt.figure(figsize=(14, 9.3), facecolor="#f9faf7")


def label(
    x: float,
    y: float,
    s: str,
    size: float = 13,
    color: str = dark,
    bold: bool = False,
    align: str = "left",
) -> None:
    fig.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "regular",
    )


def panel(x: float, y: float, w: float) -> plt.Axes:
    a = fig.add_axes((x, y, w, w * 14 / 9.3))
    a.set_axis_off()
    return a


label(0.045, 0.944, "What the AR9 DCT shortcut keeps", 26, dark, True)
label(
    0.045,
    0.894,
    "Each 8 × 8 RGB patch starts with 192 values. The shortcut keeps 32 coefficients before learned corrections.",
    14,
    gray,
)
indices = np.arange(8)
waves = np.cos(np.pi * indices[:, None] * (indices[None, :] + 0.5) / 8)
waves /= np.linalg.norm(waves, axis=1, keepdims=True)
order = sorted(((i, j) for i in range(8) for j in range(8)), key=lambda p: (sum(p), max(p)))


def mask(n: int) -> np.ndarray:
    m = np.zeros((8, 8))
    for i, j in order[:n]:
        m[i, j] = 1
    return m


a = panel(0.046, 0.21, 0.383)
a.set_xlim(0, 8)
a.set_ylim(8, 0)
for i, j in order:
    pattern = np.outer(waves[i], waves[j])
    kept = (i, j) in order[:22]
    a.imshow(
        pattern,
        cmap="gray",
        vmin=-pattern.max(),
        vmax=pattern.max(),
        extent=(j + 0.06, j + 0.94, i + 0.94, i + 0.06),
        interpolation="nearest",
        alpha=1 if kept else 0.5,
    )
    if kept:
        a.add_patch(
            Rectangle(
                (j + 0.027, i + 0.027), 0.946, 0.946, fill=False, edgecolor=green, linewidth=2
            )
        )
label(0.046, 0.831, "64 brightness patterns", 16, dark, True)
label(0.046, 0.192, "More horizontal oscillations →", 12, gray)
label(0.046, 0.144, "Green outlines mark the 22 retained patterns.", 13, green, True)
label(0.046, 0.101, "Top left is the average. Frequency increases", 12, gray)
label(0.046, 0.071, "to the right and down.", 12, gray)
label(0.477, 0.831, "Rebuilding one brightness patch", 16, dark, True)
y, x = np.indices((8, 8))
sample = np.where(x + 0.75 * y < 5, 47, 187) + 4 * y + 13 * np.cos((x - 2 * y) * 2.1)
c = dctn(sample, norm="ortho")
for k, (n, title) in enumerate([(1, "Average only"), (22, "AR9 shortcut"), (64, "All patterns")]):
    left = 0.477 + 0.165 * k
    ax = panel(left, 0.575, 0.144)
    rebuilt = idctn(c * mask(n), norm="ortho")
    ax.imshow(rebuilt, vmin=0, vmax=255, cmap="gray", interpolation="nearest")
    label(left + 0.072, 0.548, title, 12, green if n == 22 else dark, True, "center")
    label(left + 0.072, 0.516, f"{n} / 64", 12, gray, False, "center")
label(0.477, 0.446, "32 coefficients across three channels", 16, dark, True)
for k, (n, title) in enumerate(
    [(22, "Brightness"), (6, "Red − blue"), (4, "Red + blue − 2 green")]
):
    left = 0.477 + 0.165 * k
    ax = panel(left + 0.013, 0.232, 0.118)
    ax.set_xlim(0, 8)
    ax.set_ylim(8, 0)
    for i, j in order:
        ax.add_patch(
            Rectangle(
                (j + 0.045, i + 0.045), 0.91, 0.91, facecolor=green if mask(n)[i, j] else "#dce3e4"
            )
        )
    label(left + 0.072, 0.202, title, 11.5, dark, True, "center")
    label(left + 0.072, 0.165, str(n), 15, green, True, "center")
label(0.477, 0.101, "The learned encoder adjusts the 32 values. The decoder adds", 12, gray)
label(
    0.477, 0.071, "a learned correction to the inverse DCT. No pixels bypass the latent.", 12, gray
)
assert np.allclose(idctn(c, norm="ortho"), sample)
fig.savefig(root / "dct.png", dpi=150)
