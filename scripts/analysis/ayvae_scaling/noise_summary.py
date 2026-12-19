"""Compare paired high-gradient errors across seeds and build a crop viewer."""

import json

import cv2
import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.selection import FOCUS

root = ANALYSIS_OUTPUTS_DIRECTORY / "q008"
groups = {
    "text": [141, 206, 297, 298, 591, 682, 750, 778, 843, 852, 883],
    "faces": [325, 327, 343, 354, 370, 675],
}
groups["texture"] = [i for i in FOCUS if not any(i in v for v in groups.values())]
modes = ("normal", "clip", "unitclip", "matched", "cool", "sphere", "uniform", "zero")


def summarize(index: int) -> dict[str, float]:
    files = [np.load(root / "local" / str(seed) / f"{index:04d}.npz") for seed in range(8)]
    edges = files[0]["edges"]

    def stack(key: str) -> np.ndarray:
        return np.stack([f[key] for f in files])

    def tiles(array: np.ndarray) -> np.ndarray:
        return array.reshape(8, 32, 8, 32, 8).mean((2, 4)).reshape(8, -1)

    result = {}
    for key in modes[:-1]:
        errors = stack(key)
        result[key] = float(errors[:, edges].mean())
        result[key + "_tail"] = float(np.quantile(tiles(errors), 0.95, axis=1).mean())
    sensitivity = stack("sensitivity")
    per_seed = stack("normal")[:, edges].mean(1)
    result["lowJE"] = float(per_seed[sensitivity.mean((1, 2)).argmin()])
    result["highJE"] = float(per_seed[sensitivity.mean((1, 2)).argmax()])
    images = np.stack(
        [cv2.imread(str(root / "local" / str(seed) / f"{index:04d}.png")) for seed in range(8)]
    ).astype(np.float32)
    for count in (2, 4, 8):
        result[f"lowJE{count}"] = float(per_seed[:count][sensitivity[:count].mean((1, 2)).argmin()])
        result[f"random{count}"] = float(per_seed[:count].mean())
        if count > 2:
            distances = ((images[:count] - images[:count].mean(0)) ** 2).mean((1, 2, 3))
            result[f"central{count}"] = float(per_seed[:count][distances.argmin()])
    result["oracle"] = float(per_seed.min())
    for key in ("peak", "power", "sensitivity"):
        feature = stack(key)[:, edges]
        for name, select in (("min", np.argmin), ("max", np.argmax)):
            which = select(feature, axis=0)
            result[key + name] = float(
                np.take_along_axis(stack("normal")[:, edges], which[None], axis=0).mean()
            )
    for f in files:
        f.close()
    return result


def viewer() -> None:
    labels = dict(
        zip(
            modes,
            [
                "Gaussian",
                "Clip ±2",
                "Clip rescaled",
                "Gaussian ×0.959",
                "Gaussian ×0.85",
                "Sphere",
                "Uniform",
                "Zero",
            ],
            strict=True,
        )
    )
    for mode in modes:
        score = json.loads(next((root / mode).glob("final*.json")).read_text())
        print(
            mode,
            *(
                round(score[k], 6)
                for k in ("patch_fid", "fid", "psnr", "low_res_mse", "chroma_ciede2000")
            ),
        )
    options = "".join(f'<option value="{key}">{label}</option>' for key, label in labels.items())
    html = (
        """<!doctype html><meta charset=utf-8><title>AyVAE · Initial noise</title>
<style>body{background:#15181d;color:#e6edf3;font:16px system-ui;margin:2vw}header{position:sticky;top:0;background:#15181d;padding:12px 0;z-index:2}select{font:inherit;padding:5px}section{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}div{overflow:hidden;aspect-ratio:1}img{width:300%;display:block;image-rendering:pixelated;transform:translateX(-33.333333%)}div:last-child img{transform:translateX(-66.666667%)}h3{margin:24px 0 8px}</style>
<header>AyVAE · 4 calls &nbsp; Gaussian &nbsp; / &nbsp; <select onchange="document.querySelectorAll('.alt').forEach(im=>im.src=this.value+'/visual/details/'+im.dataset.file)">"""
        + options
        + """</select> &nbsp; / &nbsp; Ground truth</header>"""
    )
    html += '<p><a style="color:#a3d9ff" href="seeds.html">Compare seeds ranked by sensitivity →</a></p>'
    for group, items in groups.items():
        for i in items:
            name = f"{i:04d}.png"
            assert all((root / m / "visual" / "details" / name).exists() for m in modes)
            url = f"normal/visual/details/{name}"
            html += f'<h3>{group} · {i:04d} · {FOCUS[i][0]}</h3><section><div><img src="{url}"></div><div><img class="alt" data-file="{name}" src="cool/visual/details/{name}"></div><div><img src="{url}"></div></section>'
    (root / "index.html").write_text(html.replace('value="cool"', 'value="cool" selected'))


def seeds() -> None:
    """Order each crop by sensitivity without consulting the target image."""
    html = """<!doctype html><meta charset=utf-8><title>AyVAE · Eight seeds</title>
<style>body{background:#15181d;color:#e6edf3;font:16px system-ui;margin:2vw}section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0;overflow:hidden}img{width:100%;display:block;image-rendering:pixelated}img.truth{width:300%;transform:translateX(-66.666667%)}figcaption{padding:6px 0}a{color:#a3d9ff}</style>
<a href="index.html">← Noise distributions</a><h1>Eight Gaussian draws per image</h1>
<p>Read left to right from lowest estimated sensitivity to highest. The last panel shows ground truth. Each caption gives the seed index and edge MSE × 1,000. Lower error is better.</p>"""
    for group, items in groups.items():
        for i in items:
            scores = []
            for seed in range(8):
                with np.load(root / "local" / str(seed) / f"{i:04d}.npz") as f:
                    scores.append((f["sensitivity"].mean(), seed, f["normal"][f["edges"]].mean()))
            html += f"<h3>{group} · {i:04d} · {FOCUS[i][0]}</h3><section>"
            crops = np.stack(
                [cv2.imread(str(root / "local" / str(seed) / f"{i:04d}.png")) for seed in range(8)]
            ).astype(np.float32)
            central = ((crops - crops.mean(0)) ** 2).mean((1, 2, 3)).argmin()
            for _, seed, error in sorted(scores):
                marker = " · Closest to mean" if seed == central else ""
                html += f'<figure><img loading="lazy" src="local/{seed}/{i:04d}.png"><figcaption>Seed {seed} · {error * 1000:.2f}{marker}</figcaption></figure>'
            html += f'<figure><img class="truth" loading="lazy" src="normal/visual/details/{i:04d}.png"><figcaption>Ground truth</figcaption></figure></section>'
    (root / "seeds.html").write_text(html)


if __name__ == "__main__":
    seeds()
    viewer()
    rows = {i: summarize(i) for i in FOCUS}
    (root / "paired.json").write_text(json.dumps(rows, indent=2))
    for group, items in {**groups, "all": list(FOCUS)}.items():
        print(group, len(items))
        for key in rows[35]:
            base = "normal_tail" if key.endswith("_tail") else "normal"
            change = np.array([rows[i][key] / rows[i][base] - 1 for i in items]) * 100
            print(key, round(change.mean(), 3), int((change < 0).sum()))
