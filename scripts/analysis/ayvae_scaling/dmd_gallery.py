"""Side-by-side comparisons on the fixed Axis crops using saved RGB panels."""

import os

from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.selection import FOCUS
from stdev.training.run_paths import training_run_paths


def main() -> None:
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_dmd_v1"
    root.mkdir(exist_ok=True, parents=True)
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Steppe · DMD</title>
<style>body{font:16px system-ui;color:#e5ecec;background:#14181d;margin:0 2vw 4vw}header{position:sticky;top:0;z-index:1;background:#14181d;padding:15px 0 10px}select{margin-left:1rem;background:#283038;color:white;font:inherit;padding:5px}article,nav{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px}nav{margin-top:12px}div{aspect-ratio:1;overflow:hidden}img{width:300%;transform:translateX(-33.333333%);image-rendering:pixelated}div:last-child img{transform:translateX(-66.666667%)}h3{font-size:15px;font-weight:500;margin:24px 0 8px}</style>
<header><b>Steppe · DMD</b><select id="size"><option>100</option><option>20</option></select> M <select id="arm"><option value="half">Half</option><option value="equal">Equal</option><option value="paired">Paired control</option></select>
<nav><span>Five-hour parent</span><span id="mid">Half</span><span>Double DMD</span><span>Reference</span></nav></header>"""
    for size in (100, 20):
        html += f'<section data-size="{size}">'
        for i, (label, _, _) in FOCUS.items():
            paths = {}
            for arm in ("parent", "paired", "half", "equal", "double"):
                name = f"ayvae_s{size}m_v1" if arm == "parent" else f"ayvae_dmd_{size}_{arm}_v1"
                weights = "raw" if size == 100 and arm == "parent" else "ema"
                p = (
                    training_run_paths(name).benchmarks
                    / f"final_{weights}_1_1_0"
                    / "visual"
                    / weights
                    / "details"
                    / f"{i:04d}.png"
                )
                with Image.open(p) as img:
                    assert img.size == (768, 256)
                    img.verify()
                paths[arm] = os.path.relpath(p, root)
            html += f"<h3>{i:04d} · {label}</h3><article>"
            for arm in ("parent", "half", "double", "parent"):
                attrs = (
                    " ".join(f'data-{key}="{value}"' for key, value in paths.items())
                    if arm == "half"
                    else ""
                )
                html += f'<div><img loading="lazy" src="{paths[arm]}" {attrs}></div>'
            html += "</article>"
        html += "</section>"
    html += """<script>const sizeBox=document.querySelector('#size'),armBox=document.querySelector('#arm');function update(){document.querySelectorAll('section').forEach(s=>s.hidden=s.dataset.size!==sizeBox.value);document.querySelectorAll('img[data-half]').forEach(im=>im.src=im.dataset[armBox.value]);document.querySelector('#mid').textContent=armBox.selectedOptions[0].textContent}sizeBox.onchange=armBox.onchange=update;update()</script>"""
    (root / "index.html").write_text(html)


if __name__ == "__main__":
    main()
