"""Render the full Axis score table with a selectable comparison on 30 fixed crops."""

import argparse
import json

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.selection import FOCUS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    compact = args.compact
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_flux_v1"
    labels = {
        "truth": "Reference",
        "flux": "Native FLUX.2",
        "ay": "Ay RGB",
        "flow": "60 min EMA · 4 calls · noise 1",
        "flow_final_0": "60 min EMA · 4 calls · noise 0",
    }
    rows = []
    for path in sorted(root.glob("quality*/scores.json")):
        name = path.parent.name
        scores = json.loads(path.read_text())
        variant = "raw" if scores["raw"] else "EMA"
        calls = scores.get("calls", 4)
        labels[name] = f"90 min {variant} · {calls} calls · noise {scores['noise']:g}"
    if compact:
        labels = {
            "truth": "Reference",
            "flux": "Native FLUX.2",
            "ay": "Ay RGB",
            "quality_final_0": "502M flow · 4 calls",
            "100": "103M RF · noise 1",
        }
        for init in ("warm", "random"):
            for objective in ("reg", "flow"):
                for count in [1] if objective == "reg" else [1, 2, 4]:
                    key = f"q012{init}{objective}_final_0" + (f"_n{count}" if count != 4 else "")
                    labels[key] = f"102M {init} {objective} · {count}×"
    if args.production:
        labels = {
            "truth": "Reference",
            "flux": "Native FLUX.2 small",
            "ay": "Ay RGB",
            "quality_final_0": "502M · 4 steps",
            "q012warmflow_final_0_n2": "102M pilot · 2 steps",
            "production_final_0_n1": "102M EMA · 1 step",
            "production_final_0_n2": "102M EMA · 2 steps",
            "production_final_0": "102M EMA · 4 steps",
            "production_raw_0_n2": "102M raw · 2 steps",
            "production_final_0_n2_medium": "102M EMA · 2 · WiT",
            "production_final_0_n2_hff1": "102M EMA · 2 · target HFF",
            "production_final_0_n2_hff1.5": "102M EMA · 2 · HFF CFG 1.5",
        }
    for name, label in labels.items():
        if name == "truth":
            continue
        scores = json.loads((root / name / "scores.json").read_text())
        rows.append(
            f"""<tr><td>{label}</td><td>{scores["patch_fid"]:.4f}</td><td>{scores["fid"]:.4f}</td><td>{scores["psnr"]:.3f}</td><td>{scores["chroma_ciede2000"]:.4f}</td></tr>"""
        )
    page = """<!doctype html><meta charset=utf-8><title>FLUX.2 → Ay RGB</title>
    <style>body{background:#111;color:#eee;font:16px system-ui;margin:2rem auto;width:1080px}
    td,th{padding:4px 15px;text-align:right}td:first-child{text-align:left}tr:hover{background:#294059}
    header,section{display:grid;grid-template-columns:repeat(4,256px);gap:12px}header{position:sticky;top:0;padding:12px 0;background:#111}select{padding:6px;background:#eee}</style>
    <h1>FLUX.2 → Ay RGB</h1><p>Axis v1 1k · null HFF · seed 0 · corrected sampling</p>
    <table><tr><th>Model</th><th>Patch FID ↓</th><th>FID ↓</th><th>PSNR ↑</th><th>ΔE00 ↓</th></tr>"""
    page += "".join(rows) + "</table><h2>Compare 256 px crops</h2><header>"
    defaults = ["truth", "flux", "quality_final_0", "quality"]
    if compact:
        defaults = ["truth", "quality_final_0", "q012warmreg_final_0_n1", "q012warmflow_final_0_n2"]
        page = page.replace(
            "seed 0 · corrected sampling", "EMA · zero start except RF · Ay High RGB"
        )
    if args.production:
        defaults = ["truth", "flux", "production_final_0_n2", "production_final_0_n2_medium"]
        page = page.replace(
            "null HFF · seed 0 · corrected sampling",
            "Zero start · Ay High and null HFF unless specified · HFF rows use the target image",
        )
    for key in defaults:
        page += (
            "<select>"
            + "".join(
                f'<option value="{name}" {"selected" if name == key else ""}>{label}</option>'
                for name, label in labels.items()
            )
            + "</select>"
        )
    page += "</header>"
    for i, (name, _, _) in FOCUS.items():
        page += f"<p>{i:04d} · {name}</p><section>"
        for key in labels:
            assert (root / key / f"{i:04d}.png").is_file()
        for key in defaults:
            page += f'<img loading="lazy" src="{key}/{i:04d}.png" width="256" height="256">'
        page += "</section>"
    page += """<script>document.querySelectorAll('select').forEach((s,i)=>s.onchange=()=>document.querySelectorAll('section').forEach(row=>{let img=row.children[i];img.src=s.value+'/'+img.src.split('/').pop()}))</script>"""
    (
        root
        / ("production.html" if args.production else "compact.html" if compact else "quality.html")
    ).write_text(page)


if __name__ == "__main__":
    main()
