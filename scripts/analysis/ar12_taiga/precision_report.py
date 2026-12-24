"""Check paired numerical controls against the measured BF16 tile peaks."""

import json
import math

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
SOURCES = {"h3": "H3", "flux": "FLUX.2"}
SCENES = {"textile_large": "Textile", "border_linework": "Linework"}
PRECISION = {"optimized": "Optimized BF16", "bf16": "BF16", "fp16": "FP16", "fp32": "FP32"}


def read(source: str, effort: str) -> list[dict]:
    """Verify both geometry controls use identical images, weights, peak coordinates and seeds."""
    old = json.loads((PHASE / f"generated_tiles_{source}_{effort}.json").read_bytes())
    current = json.loads((PHASE / f"tile_precision_{source}_{effort}.json").read_bytes())
    rows = current["records"]
    if current["tf32"] or len(rows) != 16 or "5090" not in current["device"]:
        raise ValueError("Unexpected numerical path")
    for name in SCENES:
        (trial,) = [
            r for r in old if r["scene"] == name and r["state"] == "device" and r["core"] == 512
        ]
        for kind in PRECISION:
            controls = {}
            for core in (512, 768):
                (item,) = [
                    r for r in rows if (r["kind"], r["scene"], r["core"]) == (kind, name, core)
                ]
                controls[core] = item
                for key in (
                    "source",
                    "effort",
                    "seed",
                    "weights",
                    "draw",
                    "pixels",
                    "height",
                    "width",
                ):
                    assert item[key] == trial[key]
                assert item["anchor_x"] == trial["x"] and item["anchor_y"] == trial["y"]
                assert (
                    0 <= item["mae"] <= item["peak"] <= 255
                    and 0 <= item["anchor_change"] <= item["peak"]
                )
                assert item["over_32"] <= item["over_16"] <= item["over_8"] <= item["pixels"]
            a, b = controls[512], controls[768]
            assert a["full_change"] == b["full_change"] and a["full_peak"] == b["full_peak"]
            if kind == "optimized":
                assert a["full_change"] == 0 and math.isclose(
                    a["anchor_change"], trial["peak"], abs_tol=0.01
                )
    return rows


def report() -> str:
    """Include matched full-frame changes so numerical controls cannot be mistaken for identical RGB."""
    lines = [
        "# Taiga · Numerical precision near internal joins",
        "",
        "Reuse two directly generated images per source from the tile study. Textile is 1152 × 1792 pixels and linework is 1056². Mask the partial attention windows. Each GPU test keeps the same deployed BF16 weight file and identical CUDA noise. Compare the optimized BF16 implementation with standard PyTorch at three precisions. FP16 and FP32 cast the same weights before computation. TF32 is disabled. These rows test arithmetic on RTX 5090. They do not measure throughput or fidelity to an original image.",
        "",
        "Use H3 High 0188 EMA at two calls, shift 2/3, correction 0.66 and unit noise, and H3 Medium 0194 raw at one fixed call with unit noise. FLUX.2 High 0189 and Medium 0191 are raw at three calls, shift 5/6 with correction 0.4 and 0.55 and noise 0.75 and 0.3 respectively. No HFF. Keep the same seeds as in the generator gallery.",
        "",
        "All differences use clipped RGB in 8-bit levels before rounding. Compare each tiled image to its own full frame. Peak takes the largest absolute channel change. The anchor is the original optimized BF16 peak pixel with 512-pixel cores. Reuse the same anchor for every configuration in a group. The last column compares the two full frames, using optimized BF16 as reference.",
    ]
    for source, label in SOURCES.items():
        for effort in ("high", "medium"):
            rows = read(source, effort)
            lines.extend(["", f"## {label} {effort.title()}", ""])
            for scene, name in SCENES.items():
                subset = [r for r in rows if r["scene"] == scene]
                a, b = sorted(
                    (r for r in subset if r["kind"] == "optimized"), key=lambda v: v["core"]
                )
                lines.extend(
                    [
                        f"**{name}** uses seed {a['seed']}. The anchor at ({a['anchor_x']}, {a['anchor_y']}) is {a['anchor_distance']} px from a join at 512 px and {b['anchor_distance']} px away at 768 px.",
                        "",
                        "| Arithmetic | Core | Tile MAE | Peak | Anchor change | Pixels >16 | Full-frame MAE |",
                        "|---|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for r in subset:
                    lines.append(
                        f"| {PRECISION[r['kind']]} | {r['core']} | {r['mae']:.6f} | {r['peak']:.4f} | {r['anchor_change']:.4f} | {r['over_16']} | {r['full_change']:.5f} |"
                    )
                lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    body = report()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "taiga_precision.md").write_text(body)
    print(body)
