"""Build full-size native/translated comparison panels and an offline wipe viewer."""

import json
import os
from pathlib import Path

import cv2
import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import AXIS
from stdev.pipelines.ayvae.pretrain.selection import FOCUS

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_qwen_v1"
DEST = ROOT / "comparison"
OPTIONS = {
    "native": "Native Qwen Image 2.1",
    "multi_ema_4_0.5_a0": "AyVAE · Balanced",
    "multi_ema_4_0": "AyVAE · Zero noise",
    "multi_ema_4_1_a0": "AyVAE · Texture",
    "truth": "Original",
}


def link(source: Path, target: Path) -> None:
    if not target.exists():
        os.link(source, target)


def main() -> None:
    for key in [*OPTIONS, "side_by_side", "details"]:
        (DEST / key).mkdir(exist_ok=True, parents=True)
    cases = []
    for i, (name, x, y) in FOCUS.items():
        file = f"{i:04d}.png"
        link(AXIS / "ground_truth" / file, DEST / "truth" / file)
        cases.append([file, f"{i:04d} · {name.replace('_', ' ')}", x, y])
    for i in range(16):
        file = f"layer_{i // 8}_{2 * (i % 8)}.png"
        for key in OPTIONS:
            link(ROOT / key / file, DEST / key / file)
        cases.append([file, f"RGBA · Layer {i + 1}", 512, 512])
    grid = np.indices((1024, 1024)) // 24
    checker = (106 + 79 * ((grid[0] + grid[1]) % 2))[:, :, None].astype(np.float32)
    for file, title, x, y in cases:
        views = []
        for key in OPTIONS:
            image = cv2.imread(str(DEST / key / file), cv2.IMREAD_UNCHANGED)
            assert image.shape[:2] == (1024, 1024)
            if image.shape[2] == 4:
                alpha = image[:, :, 3:] / 255.0
                image = np.rint(image[:, :, :3] * alpha + checker * (1 - alpha)).astype(np.uint8)
            views.append(image)
        if file.startswith("layer"):
            alpha = cv2.imread(str(DEST / "truth" / file), -1)[:, :, 3]
            edges = cv2.morphologyEx(alpha, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
            _, _, _, (x, y) = cv2.minMaxLoc(cv2.blur(edges, (192, 192)))
        x, y = np.clip([x, y], 128, 896)
        for folder, panels, labels in [
            (
                "side_by_side",
                views[:2],
                ["Native Qwen Image 2.1", "AyVAE RGBA   /   4 steps   /   RGB noise 0.5"],
            ),
            (
                "details",
                [
                    cv2.resize(
                        v[y - 128 : y + 128, x - 128 : x + 128],
                        (512, 512),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    for v in views
                ],
                ["Native Qwen", "AyVAE 0.5", "AyVAE 0", "AyVAE 1", "Original"],
            ),
        ]:
            board = np.concatenate(panels, axis=1)
            header = np.full((52, board.shape[1], 3), 26, np.uint8)
            for n, label in enumerate(labels):
                cv2.putText(
                    header,
                    label,
                    (n * panels[0].shape[1] + 16, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.77,
                    (240, 244, 246),
                    1,
                    cv2.LINE_AA,
                )
            assert cv2.imwrite(str(DEST / folder / file), np.vstack([header, board]))
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Qwen 2.1 / AyVAE</title>
<style>
body{background:#11151b;color:#eef3fa;font:15px system-ui;margin:auto;max-width:1050px;padding:12px}h1{font-size:21px}p{color:#bbc6d6}button,select{background:#232c39;color:white;border:1px solid #4b5768;border-radius:6px;padding:8px;max-width:100%}
nav,footer{display:flex;flex-wrap:wrap;align-items:center;gap:9px;margin:10px 0}a{color:#91ceff}#stage{position:relative;width:min(100%,76vh);margin:auto;aspect-ratio:1;touch-action:none;cursor:ew-resize;--split:50%}#stage img{position:absolute;inset:0;width:100%;background:var(--bg,repeating-conic-gradient(#aaa 0 25%,#ddd 0 50%) 0 0 / 38px 38px)}#right{clip-path:inset(0 0 0 var(--split))}#bar{position:absolute;left:var(--split);height:100%;width:2px;background:white;box-shadow:0 0 4px #000}#bar:after{content:'↔';position:absolute;top:48%;left:-15px;text-align:center;border-radius:50%;background:#111e;line-height:32px;width:32px}input{width:100%;accent-color:#70bafd}
</style>
<h1>Qwen Image 2.1 / AyVAE RGBA</h1>
<nav><button id=prev>←</button><select id=scene></select><button id=next>→</button><select id=bg><option value="">Checker</option><option>Black</option><option>White</option><option>RoyalBlue</option></select></nav>
<nav>Left <select id=a></select> Right <select id=b></select></nav>
<div id=stage><img id=left><img id=right><div id=bar></div></div>
<input type=range min=0 max=100 value=50 id=range aria-label="Split position">
<footer><a id=panel>Side by side</a><a id=crop>2× details</a><a id=l>Left PNG</a><a id=r>Right PNG</a><a id=original>Original</a></footer>
<p>Drag the divider. Use ← and → to change images. The final 16 cases have transparent backgrounds. All AyVAE outputs use four steps, EMA, null HFF and zero alpha noise. RGB noise is 0.5 for Balanced and 1 for Texture. The static side-by-side panels always show Balanced.</p>
<script>
const cases=CASES, options=OPTIONS;
const get=id=>document.getElementById(id);
cases.forEach(([f,title],i)=>get('scene').add(new Option(title,i)));
for(const id of ['a','b'])Object.entries(options).forEach(([k,label])=>get(id).add(new Option(label,k)));
get('b').selectedIndex=1;
function refresh(){const file=cases[get('scene').selectedIndex][0];for(const [side,id,link] of [['left','a','l'],['right','b','r']])get(link).href=get(side).src=get(id).value+'/'+file;
get('panel').href='side_by_side/'+file;get('crop').href='details/'+file;get('original').href='truth/'+file}
for(const id of ['scene','a','b'])get(id).onchange=refresh;
function advance(n){let s=get('scene');s.selectedIndex=(s.selectedIndex+n+cases.length)%cases.length;refresh()}
get('prev').onclick=()=>advance(-1);get('next').onclick=()=>advance(1);
document.onkeydown=e=>{if(['SELECT','INPUT'].includes(e.target.tagName))return;if(e.key==='ArrowLeft')advance(-1);if(e.key==='ArrowRight')advance(1)};
const stage=get('stage'),range=get('range');range.oninput=()=>stage.style.setProperty('--split',range.value+'%');
function move(e){let rect=stage.getBoundingClientRect();range.value=100*(e.clientX-rect.left)/rect.width;range.oninput()}
stage.onpointerdown=e=>{e.preventDefault();stage.setPointerCapture(e.pointerId);move(e)};stage.onpointermove=e=>{if(stage.hasPointerCapture(e.pointerId))move(e)};
get('bg').onchange=e=>stage.style.setProperty('--bg',e.target.value);refresh()
</script>"""
    (DEST / "index.html").write_text(
        html.replace("CASES", json.dumps(cases)).replace("OPTIONS", json.dumps(OPTIONS))
    )


if __name__ == "__main__":
    main()
