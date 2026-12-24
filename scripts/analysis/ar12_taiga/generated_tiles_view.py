"""Present matched worst-case crops and boundary statistics without hiding the remaining samples."""

import argparse
import base64
import hashlib
import json
import math
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generated_tiles import CROP, EFFORTS, MODES, PARTIAL, PHASE, ROOT, SOURCES, TRIALS
from viewer import validate_document, write

TEMPLATE = Path(__file__).with_name("generated_tiles.html")
OUTPUT = ROOT.parent
FAMILIES = {"flux": "FLUX.2 Klein 4B", "h3": "MiniMax-H3-Image"}


def read_rows(source: str, effort: str) -> list[dict]:
    """Require one measurement per scene and tiling mode from the selected weights."""
    file = PHASE / f"generated_tiles_{source}_{effort}.json"
    rows = json.loads(file.read_bytes())
    artifacts = json.loads((PHASE / "artifacts.json").read_bytes())
    (artifact,) = [
        item
        for item in artifacts
        if item["source"] == source and item["effort"] == effort and item["kind"] == "decoder"
    ]
    assert len(rows) == len(TRIALS) * len(MODES)
    for scene in TRIALS:
        stage = "masked" if scene in PARTIAL else "selected"
        report = json.loads((ROOT / stage / source / scene.name / "review.json").read_bytes())
        for where, core in MODES:
            (row,) = [
                r
                for r in rows
                if r["scene"] == scene.name and r["state"] == where and r["core"] == core
            ]
            assert row["weights"] == artifact["sha256"]
            assert row["effort"] == effort and row["source"] == source
            assert row["seed"] == report["settings"]["seed"]
            assert row["draw"] == report["settings"]["trial"]["sha256"]
            assert row["width"] == scene.width and row["height"] == scene.height
            assert row["pixels"] == scene.width * scene.height
            assert row["left"] <= row["x"] < row["left"] + CROP
            assert row["top"] <= row["y"] < row["top"] + CROP
            assert 0 <= row["mae"] <= row["peak"] <= 255
            assert row["over_32"] <= row["over_16"] <= row["over_8"] <= row["pixels"]
            assert 0 <= row["adjacent_over_16"] <= min(row["over_16"], row["adjacent"])
            assert math.isclose(
                row["mae"],
                (
                    row["adjacent"] * row["adjacent_mae"]
                    + (row["pixels"] - row["adjacent"]) * row["interior_mae"]
                )
                / row["pixels"],
                abs_tol=1e-5,
            )
            if where == "device" and core == 512:
                prior = report["efforts"][effort]
                assert math.isclose(row["mae"], prior["tiled"]["mae"], abs_tol=0.001)
                assert math.isclose(row["peak"], prior["tile_max"], abs_tol=0.01)
            folder = ROOT / "tile_crops" / source / effort / scene.name / f"{where}_{core}"
            crops = {}
            for image in ("full", "tiled", "difference"):
                data = (folder / (image + ".png")).read_bytes()
                if hashlib.sha256(data).hexdigest() != row["files"][image] or struct.unpack(
                    ">II", data[16:24]
                ) != (CROP, CROP):
                    raise ValueError((folder, image))
                crops[image] = "data:image/png;base64," + base64.b64encode(data).decode()
            row["crops"] = crops
    return rows


def aggregate(items: list[dict]) -> dict:
    """Average per-image differences, then pool threshold counts with matched denominators."""
    pixels = sum(r["pixels"] for r in items)
    adjacent = sum(r["adjacent"] for r in items)
    outside = pixels - adjacent
    hits = sum(r["over_16"] for r in items)
    near = sum(r["adjacent_over_16"] for r in items)
    fields = ("mae", "join_gradient", "all_gradient", "adjacent_mae", "interior_mae")
    return dict(
        **{key: statistics.mean(r[key] for r in items) for key in fields},
        pixels=pixels,
        hits=hits,
        adjacent=adjacent,
        near=near,
        near_rate=1e6 * near / adjacent,
        interior_rate=1e6 * (hits - near) / outside,
        largest=max(r["peak"] for r in items),
        peak_block_mae=max(r["peak_block_mae"] for r in items),
    )


def report(rows: list[dict]) -> str:
    """Describe all configurations and the largest single-pixel example for each one."""
    lines = [
        "# Taiga · Tile boundaries on generator outputs",
        "",
        "Each of nine draws per generator supplies a fixed normalized latent. Compare "
        "optimized eager BF16 tiled output against the corresponding full-frame decode "
        "with identical decoder noise. Use one 1024² portrait, the four larger frames and "
        "the four 1056² draws with masked partial windows. Each decoder receives the same "
        "image codes. HFF is off. Clip RGB to the unit interval before differencing. "
        "All differences are in 8-bit levels before rounding.",
        "",
        "Use the deployment samplers. H3 High is 0188 EMA, two calls, shift 2/3, correction "
        "0.66, unit noise. Medium is 0194 raw, one call and unit noise. Low is 0192 EMA. "
        "FLUX.2 High is 0189 raw, Medium is 0191 raw, both three calls at shift 5/6 with "
        "correction 0.40 and 0.55 and noise 0.75 and 0.3. Low is 0193 raw. Both Low decoders "
        "are deterministic. Host state uses two blocks between pinned transfers on the "
        "stochastic models. Reuse the CUDA noise field for this test.",
        "",
        "Join measures the mean absolute change in the signed residual across every internal "
        "join. All uses all neighboring pairs along both axes. Near covers eight pixels "
        "on each side of a join, counting intersections once. Away covers the rest. "
        "Average errors within each image, then average the nine images equally. "
        "Count a pixel once if any channel changes by more than 16. Rates use pooled "
        "pixel counts per million in the indicated region.",
        "",
        "| Generator | Effort | State | Core | MAE | Join / all | Near / away MAE | Pixels >16 | Near / away per million |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    maxima = []
    for source in ("h3", "flux"):
        for effort in EFFORTS:
            for state, core in MODES:
                group = [
                    r
                    for r in rows
                    if (r["source"], r["effort"], r["state"], r["core"])
                    == (source, effort, state, core)
                ]
                assert len(group) == len(TRIALS)
                stats = aggregate(group)
                name = FAMILIES[source] + " " + effort.title()
                lines.append(
                    f"| {FAMILIES[source]} | {effort.title()} | {state} | {core} | {stats['mae']:.4f} | "
                    f"{stats['join_gradient']:.4f} / {stats['all_gradient']:.4f} | "
                    f"{stats['adjacent_mae']:.4f} / {stats['interior_mae']:.4f} | "
                    f"{stats['hits']:,} / {stats['pixels']:,} | {stats['near_rate']:.2f} / {stats['interior_rate']:.2f} |"
                )
                peak = max(group, key=lambda item: item["peak"])
                maxima.append(
                    f"| {name} | {state} | {core} | {peak['scene']} | {peak['peak']:.3f} | "
                    f"{peak['x']}, {peak['y']} | {peak['distance']} | {stats['peak_block_mae']:.3f} |"
                )
    lines.extend(
        [
            "",
            "## Peak changes",
            "",
            "Coordinates start at zero. A distance of zero means a pixel on either side of a join. "
            "The final column is the largest mean absolute error of a 16 × 16 RGB block across "
            "all nine images, with stride eight. It can occur in another image. Peaks help locate "
            "changes for inspection. They do not establish perceptual severity or a cause.",
            "",
            "| Decoder | State | Core | Scene | Peak | x, y | Distance to join | Worst block MAE |",
            "|---|---|---:|---|---:|---|---:|---:|",
            *maxima,
        ]
    )
    return "\n".join(lines) + "\n"


def publish(rows: list[dict], output: Path, copy: Path | None = None) -> None:
    """Emit an offline viewer with original PNG crops and a lossless standalone copy."""
    markdown = report(rows)
    data = dict(rows=rows, families=FAMILIES, crop=CROP, markdown=markdown)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    template = TEMPLATE.read_text()
    local = template.replace(
        "<script>", '<script src="tile_crops.js"></script>\n<script>', 1
    ).replace("__TAIGA_DATA__", "window.taigaCrops")
    validate_document(local)
    write(output / "taiga_tiles.md", markdown)
    write(output / "tile_crops.js", "window.taigaCrops=" + payload + ";\n")
    write(output / "tile_crops.html", local)
    if copy:
        document = template.replace("__TAIGA_DATA__", payload)
        validate_document(document)
        write(copy, document)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", type=Path)
    args = parser.parse_args()
    rows = [r for s in SOURCES for e in EFFORTS for r in read_rows(s, e)]
    publish(rows, OUTPUT, args.copy)
    print(len(rows), "comparisons")


if __name__ == "__main__":
    main()
