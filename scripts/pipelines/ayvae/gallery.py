"""Export a portable, offline contact sheet for one completed 30-image visual check."""

import argparse
import base64
from collections import defaultdict
from html import escape
from pathlib import Path

from stdev.pipelines.ayvae.pretrain.config import RUN, read_json
from stdev.training.run_paths import training_run_paths

STYLE = """
*{box-sizing:border-box}
html{scroll-padding-top:15px}
body{color:#202620;background:#f5f4ef;margin:0;font:16px/1.45 system-ui,sans-serif}
main{max-width:1664px;margin:auto;padding:24px clamp(12px,2vw,36px) 60px}
header{border-top:4px solid #225844;padding-top:12px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(29px,4vw,48px);letter-spacing:-.045em;line-height:1.14;margin:12px 0}
small{font-size:13px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:#42624f}
p{color:#4e554e;max-width:90ch;margin-bottom:16px}
nav,dl{display:flex;flex-wrap:wrap;gap:8px}
dl{gap:24px;margin:20px 0}
dt{font-size:13px;color:#515950}
dd{margin:0;font-size:24px;font-variant-numeric:tabular-nums}
a{color:#205b46;text-decoration:none}
nav a{border:1px solid #c8cec3;border-radius:6px;padding:6px 10px;background:#fff}
a:focus,a:hover{color:#102f25;background:#dcebe0;text-decoration:underline}
h2{border-top:1px solid #bfc6bb;margin-top:32px;padding:13px 0;font-size:23px;letter-spacing:-.03em}
h2 a{float:right;font-size:14px;font-weight:500;letter-spacing:0;padding-top:6px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
article{background:white;border:1px solid #d7dcd3;border-radius:7px;overflow:hidden}
h3{font-size:17px;padding:12px 12px 5px}
h3 span{color:#677663;font-weight:500;font-size:14px;margin-right:12px}
.labels,.scores{display:grid;grid-template-columns:repeat(3,1fr);text-align:center}
.labels{color:#545c55;font-size:13px;padding:4px 0 7px}
.scores{color:#425249;font-size:14px;padding:8px 0 10px;font-variant-numeric:tabular-nums}
img{display:block;width:100%;height:auto}
@media(max-width:1050px){.grid{grid-template-columns:1fr}main{max-width:820px}}
@media(max-width:520px){
main{padding-top:12px}header{padding-top:8px}small{font-size:11px}h1{font-size:25px;margin:9px 0}
p{font-size:14px;margin-bottom:10px}dl{justify-content:space-between;gap:4px;margin:13px 0}
dt{font-size:11px}dd{font-size:18px}nav{gap:5px;padding-bottom:2px}
nav a{font-size:12px;white-space:nowrap;padding:4px 6px}h2{font-size:20px;margin-top:16px;padding:8px 0}
.scores,.labels{font-size:11px}.scores{display:flex;justify-content:space-evenly}
}
@media print{body{background:white}nav,h2 a{display:none}article{break-inside:avoid}h2{break-after:avoid}}
"""


def title(name: str) -> str:
    return escape(name.replace("_", " ").removesuffix(" Photo").strip())


def panel(directory: Path, row: dict) -> str:
    name = row["name"]
    if not name.isdigit():
        raise ValueError(name)
    label = row["detail"].replace("_", " ").capitalize()
    encoded = base64.b64encode((directory / "details" / f"{name}.png").read_bytes()).decode()
    return f"""<article>
<h3><span>{name}</span>{escape(label)}</h3>
<div class="labels"><span>Bicubic input</span><span>Prediction</span><span>Ground truth</span></div>
<img width="768" height="256" alt="{escape(label)} comparison" src="data:image/png;base64,{encoded}">
<div class="scores"><span>{row["psnr"]:.2f} dB</span>
<span>MSE {row["low_res_mse"]:.5f}</span><span>ΔE₀₀ {row["chroma_ciede2000"]:.2f}</span></div>
</article>"""


def export(directory: Path) -> Path:
    scores = read_json(directory / "metrics.json")
    entries = read_json(directory / "images.json").get("images", [])
    if len(entries) != 30 or scores.get("samples") != 30:
        raise ValueError(f"A finished visual check is required at {directory}")
    groups = defaultdict(list)
    for row in entries:
        groups[row["category"]].append(row)
    navigation = []
    sections = []
    for i, (category, rows) in enumerate(groups.items()):
        name = title(category)
        navigation.append(f'<a href="#set{i}">{name} · {len(rows)}</a>')
        cards = "".join(panel(directory, row) for row in rows)
        sections.append(
            f'<section id="set{i}"><h2>{name}<a href="#top">Back to top ↑</a></h2>'
            f'<div class="grid">{cards}</div></section>'
        )
    condition = (
        "Null HFF"
        if scores.get("hff", "null") == "null"
        else f"Target HFF · CFG {scores.get('guidance', 1):g}"
    )
    heading = f"Steppe–AyVAE · {scores['active_hours']:.2f} h · {escape(scores['weights'])} weights"
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{heading}</title><style>{STYLE}</style></head>
<body><main id="top">
<header><small>Axis v1 · 30 selected images · Step {scores["step"]:,}</small>
<h1>{heading}</h1>
<p>Each panel compares the same 256 × 256 detail. Scores use the full 1024 × 1024 image.
PSNR measures agreement with the target. Low-resolution MSE and chroma ΔE₀₀ measure agreement
with the 512 × 512 input after downsampling. The selection spans all eight classes.</p>
<dl><div><dt>Mean PSNR ↑</dt><dd>{scores["psnr"]:.2f} dB</dd></div>
<div><dt>Low-resolution MSE ↓</dt><dd>{scores["low_res_mse"]:.6f}</dd></div>
<div><dt>Chroma ΔE₀₀ ↓</dt><dd>{scores["chroma_ciede2000"]:.3f}</dd></div></dl>
<p>Opaque RGB · Ay teacher · {scores["calls"]} {escape(scores["sampler"])} calls · Shift {scores["shift"]} ·
Correction {scores["correction"]} · {condition} · Seed {scores["seed"]}</p>
<nav aria-label="Jump to class">{"".join(navigation)}</nav></header>
{"".join(sections)}</main></body></html>"""
    destination = directory / "inspection.html"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="Hour or manual check directory name, for example hour_01")
    parser.add_argument("--weights", choices=("raw", "ema"), default="raw")
    parser.add_argument("--run-name", default=RUN)
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    print(export(paths.benchmarks / args.label / "visual" / args.weights))


if __name__ == "__main__":
    main()
