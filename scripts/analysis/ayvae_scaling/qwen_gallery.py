"""Side by side straight RGBA layers with selectable backgrounds and Axis detail crops."""

import argparse
import json
import statistics

import cv2

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import AXIS
from stdev.pipelines.ayvae.pretrain.selection import FOCUS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ming", action="store_true")
    parser.add_argument("--paired-speed", action="store_true")
    parser.add_argument("--rf4", action="store_true")
    args = parser.parse_args()
    if args.rf4:
        args.paired_speed = True
    ming = args.ming
    root = ANALYSIS_OUTPUTS_DIRECTORY / ("ayvae_ming_v1" if ming else "ayvae_qwen_v1")
    labels = {
        "truth": "Target",
        "native": "Ming native" if ming else "Qwen native",
        "multi_ema_1_0": "EMA · 1 step · zero",
        "multi_ema_2_0": "EMA · 2 steps · zero",
        "multi_raw_2_0": "Raw · 2 steps · zero",
        "multi_ema_4_0": "EMA · 4 steps · zero",
        "multi_ema_2_1": "EMA · 2 steps · noise",
        "multi_ema_4_1": "EMA · 4 steps · noise",
        "multi_ema_2_0_hff": "EMA · 2 steps · target HFF",
    }
    for calls in (2, 4):
        for scale in ("0.5", "0.75", "1"):
            key = f"multi_ema_{calls}_{scale}"
            if scale == "0.5" and (root / key / "scores.json").exists():
                labels[key] = f"EMA · {calls} steps · all {scale}"
            if (root / (key + "_a0") / "scores.json").exists():
                labels[key + "_a0"] = f"EMA · {calls} steps · RGB {scale}, α 0"
    if args.paired_speed:
        assert not ming
        root = root.with_name(root.name + "_speed")
        labels = {"truth": "Target", "native": "Qwen native"}
        if (root / "native_fresh" / "scores.json").exists():
            labels["native_fresh"] = "Native · channels last"
        for file in sorted(root.glob("multi_ema_*/scores.json")):
            key = file.parent.name
            _, _, calls, scale, *options = key.split("_")
            effort = "Medium" if "medium" in options else "High"
            suffix = " · fresh" if "fresh" in options else ""
            labels[key] = f"{effort} · {calls}× · RGB {scale}{suffix}"
        if args.rf4:
            for file in sorted(root.glob("rf4_*/scores.json")):
                key = file.parent.name
                _, weights, _, scale, *options = key.split("_")
                effort = "Medium" if "medium" in options else "High"
                labels[key] = f"RF {weights.upper()} · {effort} · RGB {scale}"
    (root / "truth").mkdir(exist_ok=True)
    page = """<!doctype html><meta charset="utf-8"><title>Qwen 2.1 → Ay RGBA</title>
    <style>body{margin:2em auto;width:95%;max-width:1360px;background:#13171e;color:#e8edf2;font:16px system-ui}
    th,td{padding:5px 12px;text-align:right}td:first-child{text-align:left}tr:hover{background:#27445c}section,nav{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
    header{position:sticky;top:0;background:#13171e;padding:12px 0;z-index:1}select,button{padding:6px}img{width:100%;display:block;background:var(--bg,repeating-conic-gradient(#bbb 0 25%,#eee 0 50%) 0 0 / 32px 32px)}
    .axis img{max-width:256px}a{color:#a5dafa}</style><h1>Qwen Image 2.1 → AyVAE RGBA</h1>
    <p>RGB metrics on Axis v1 1k. Alpha error and black/white composite PSNR on 64 held-out Prism layers. Target HFF requires reference pixels. Click any image for the PNG.</p>
    <table><tr><th>Model</th><th>Patch FID ↓</th><th>FID ↓</th><th>PSNR ↑</th><th>Alpha MAE ↓</th><th>Edge MAE ↓</th><th>Composite dB ↑</th></tr>"""
    if args.paired_speed:
        page = page.replace(
            "Target HFF requires reference pixels.",
            "Null HFF, zero alpha noise. Median latency in ms for 1024² RGBA, batch one. Each row includes its paired native timing. Fresh rows draw new noise for each image and use a channels-last native baseline.",
        ).replace("<th>Patch FID", "<th>Native ms</th><th>Path ms</th><th>Patch FID")
    isolated = root / "isolated.json"
    solo = json.loads(isolated.read_text()) if args.paired_speed and isolated.exists() else {}
    if solo:
        page = page.replace("<th>Path ms</th>", "<th>Path ms</th><th>Isolated ms</th>")
    for name, label in labels.items():
        if name == "truth":
            continue
        scores = json.loads((root / name / "scores.json").read_text())
        layers = json.loads((root / name / "holdout.json").read_text())["summary"]["layers"]
        times = ""
        if args.paired_speed:
            timings = json.loads((root / name / "speed.json").read_text())
            times = "".join(
                f"<td>{statistics.median(timings[k]):.1f}</td>" for k in ("native", "candidate")
            )
        if solo:
            times += (
                f"<td>{statistics.median(solo[name]):.1f}</td>" if name in solo else "<td>—</td>"
            )
        page += f"""<tr><td>{label}</td>{times}<td>{scores["patch_fid"]:.4f}</td><td>{scores["fid"]:.4f}</td><td>{scores["psnr"]:.3f}</td><td>{layers["alpha_mae"]:.5f}</td><td>{layers["edge_mae"]:.5f}</td><td>{layers["composite_psnr"]:.2f}</td></tr>"""
    page += (
        '</table><header><p><a href="#layers">Layers</a> · <a href="#axis">Axis</a>　 Background '
    )
    for label, color in [
        ("Checker", ""),
        ("Black", "#000"),
        ("White", "#fff"),
        ("Blue", "#2777ee"),
    ]:
        page += f"""<button onclick="document.body.style.setProperty('--bg','{color}')">{label}</button> """
    page += "</p><nav>"
    defaults = ["truth", "native", "multi_ema_2_0", "multi_ema_2_1"]
    if "multi_ema_4_0.5_a0" in labels:
        defaults = ["truth", "native", "multi_ema_4_0", "multi_ema_4_0.5_a0"]
    if args.paired_speed:
        defaults = ["truth", "native", "multi_ema_1_0_medium", "multi_ema_2_0.5_a0_medium_fresh"]
    if args.rf4:
        defaults = [
            "truth",
            "multi_ema_1_1_a0_medium_fresh",
            "rf4_ema_1_1_a0_medium_fresh",
            "multi_ema_4_1_a0_medium_fresh",
        ]
        page = page.replace("AyVAE RGBA</h1>", "AyVAE RGBA · four to one</h1>")
    for key in defaults:
        page += (
            "<select>"
            + "".join(
                f'<option value="{name}" {"selected" if key == name else ""}>{label}</option>'
                for name, label in labels.items()
            )
            + "</select>"
        )
    page += '</nav></header><h2 id="layers">PrismLayersPro</h2>'

    def row(file: str) -> str:
        for key in labels:
            assert (root / key / file).exists()
        return (
            "<section>"
            + "".join(
                f'<a href="{key}/{file}"><img loading="lazy" src="{key}/{file}"></a>'
                for key in defaults
            )
            + "</section>"
        )

    for rank in range(2):
        for index in range(0, 16, 2):
            file = f"layer_{rank}_{index}.png"
            (root / "truth" / file).write_bytes(
                (root / "native" / file.replace("layer", "truth")).read_bytes()
            )
            page += f"<p>Layer {rank * 8 + index // 2 + 1}</p>" + row(file)
    page += '<div class="axis"><h2 id="axis">Axis v1 · 256 px crops</h2>'
    for i, (name, x, y) in FOCUS.items():
        file = f"{i:04d}.png"
        image = cv2.imread(str(AXIS / "ground_truth" / file))
        x, y = min(896, max(128, x)), min(896, max(128, y))
        assert cv2.imwrite(str(root / "truth" / file), image[y - 128 : y + 128, x - 128 : x + 128])
        page += f"<p>{i:04d} · {name}</p>" + row(file)
    page += """</div><script>document.querySelectorAll('select').forEach((s,i)=>s.onchange=()=>document.querySelectorAll('section').forEach(row=>{let a=row.children[i];let img=a.firstChild;a.href=img.src=s.value+'/'+img.src.split('/').pop()}))</script>"""
    if ming:
        page = page.replace("Qwen 2.1", "Ming Image 0.2").replace(
            "Qwen Image 2.1", "Ming Image 0.2"
        )
    (root / ("rf4.html" if args.rf4 else "index.html")).write_text(page)


if __name__ == "__main__":
    main()
