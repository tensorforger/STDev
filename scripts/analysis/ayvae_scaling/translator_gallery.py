"""Fixed Axis texture crops and held-out transfer curves for the FLUX.2 pilot."""

import json

import cv2
import matplotlib.pyplot as plt

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import AXIS
from stdev.pipelines.ayvae.pretrain.selection import FOCUS
from stdev.pipelines.ayvae.translator import run


def main() -> None:
    directory = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_flux_v1"
    directory.mkdir(exist_ok=True, parents=True)
    labels = {
        "truth": "Reference",
        "flux": "FLUX.2",
        "ay": "Ay RGB",
        "ridge": "Linear",
        "flow_2100": "35 min flow",
        "flow": "60 min flow",
        "rf": "503M RF",
        "100": "103M RF",
        "20": "20M RF",
    }
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for kind in ("flow", "rf", "100", "20"):
        rows = [
            json.loads(line)
            for line in (run(kind) / "curve.jsonl").read_text().splitlines()
            if "validation" in line
        ]
        axis = axes[int(kind != "flow")]
        axis.plot(
            [r["seconds"] / 60 for r in rows[1:]],
            [r["validation"] for r in rows[1:]],
            "o-",
            label=f"{labels[kind]} · start {rows[0]['validation']:.3f}",
        )
    for axis, title in zip(
        axes, ["Flow velocity · null HFF", "RF velocity · mixed HFF"], strict=True
    ):
        axis.set(title=title, xlabel="Training time (minutes)", ylabel="Held-out MSE")
        axis.legend()
        axis.grid(alpha=0.25)
    figure.savefig(directory / "curves.png", dpi=160)
    html = [
        '<meta charset="utf-8"><title>FLUX.2 → Ay RGB</title><style>body{background:#111;color:#eee;font:16px system-ui}th{background:#111;position:sticky;top:0}img{display:block}td{padding:2px}</style><h1>FLUX.2 → Ay RGB</h1><p>Axis v1 · 256 px crops · EMA · null HFF · seed 0</p><img src="curves.png" width="960"><table><tr>'
    ]
    for label in labels.values():
        html.append(f"<th>{label}</th>")
    (directory / "truth").mkdir(exist_ok=True)
    for i, (name, x, y) in FOCUS.items():
        image = cv2.imread(str(AXIS / "ground_truth" / f"{i:04d}.png"))
        x, y = min(896, max(128, x)), min(896, max(128, y))
        assert cv2.imwrite(
            str(directory / "truth" / f"{i:04d}.png"), image[y - 128 : y + 128, x - 128 : x + 128]
        )
        html.append(f'<tr><td colspan="9">{i:04d} · {name}</td></tr><tr>')
        for key in labels:
            path = f"{key}/{i:04d}.png"
            assert (directory / path).is_file(), path
            html.append(f'<td><img loading="lazy" width="256" src="{path}"></td>')
        html.append("</tr>")
    (directory / "index.html").write_text("".join(html) + "</table>")


if __name__ == "__main__":
    main()
