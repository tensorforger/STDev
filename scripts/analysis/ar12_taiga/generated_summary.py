"""Verify the direct-sample ledger and report both generator families, stratified by resolution."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from generated_inputs import REVISIONS, SUITE
from noise_summary import summary as noise_summary

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
NAMES = dict(flux="FLUX.2 Klein 4B", h3="MiniMax-H3-Image")
EFFORTS = ("high", "medium", "low")


def validate(data: dict, preview: bool) -> None:
    """Require matching captions and seeds across generators and exact selected packages."""
    if (
        data["stage"] != ("preview" if preview else "selected")
        or data["rows"].keys() != NAMES.keys()
    ):
        raise ValueError("Unexpected stage or generators")
    caption_sets = []
    if not preview:
        artifacts = json.loads((PHASE / "artifacts.json").read_bytes())
        selections = json.loads((PHASE / "status.json").read_bytes())["selections"]
        history = {r["key"]: r for r in json.loads((PHASE / "results.json").read_bytes())}
    for source, rows in data["rows"].items():
        captions = []
        if not rows or (not preview and len(rows) != 16):
            raise ValueError(source)
        for order, row in enumerate(rows):
            info = row["settings"]
            trial = info["trial"]
            (i,) = [
                idx
                for idx, scene in enumerate(SUITE)
                if all(
                    getattr(scene, k) == trial[k]
                    for k in ("name", "height", "width", "prompt", "seed")
                )
            ]
            if (not preview and i != order) or trial["revision"] != REVISIONS[source]:
                raise ValueError("Expected original ordered sampler inputs")
            if info["weights"] != rows[0]["settings"]["weights"] or info["stage"] != data["stage"]:
                raise ValueError("Mismatched weights or stage")
            if (trial["source"], trial["steps"], trial["dtype"]) != (
                source,
                4 if source == "flux" else 6,
                "bfloat16",
            ):
                raise ValueError(trial)
            captions.append(tuple(trial[k] for k in ("name", "prompt", "width", "height", "seed")))
            if (info["seed"], info["second_seed"]) != (917 + i, 6129 + i):
                raise ValueError("Unexpected decoder seeds")
            if info["repeat"] != (not preview) or info["tiles"] != (
                not preview and (i == 0 or i >= 12)
            ):
                raise ValueError("Missing diagnostic")
            if len(row["files"]) != (8 if preview else 10) or (source == "flux") != (
                "raw_pipeline" in row
            ):
                raise ValueError("Incomplete sample")
            for level in EFFORTS:
                effort = row["efforts"][level]
                if ("repeat" in effort) != (info["repeat"] and level != "low") or (
                    "tiled" in effort
                ) != info["tiles"]:
                    raise ValueError((source, i, level))
                if preview:
                    continue
                w = info["weights"][level]
                score = history[selections[source][level]]
                (record,) = [
                    item
                    for item in artifacts
                    if item["kind"] == "decoder"
                    and item["source"] == source
                    and item["effort"] == level
                ]
                if (
                    any(w[key] != record[key] for key in ("run", "steps", "sha256"))
                    or w["run"] != score["name"]
                ):
                    raise ValueError("Export identity mismatch")
                if not info["device"].startswith("cuda") or any(
                    bool(score.get(key)) != value for key, value in w["capture"].items()
                ):
                    raise ValueError("Graph variant mismatch")
        if len(captions) != len(set(captions)):
            raise ValueError("Duplicate sample")
        caption_sets.append(captions)
    if not preview and caption_sets[0] != caption_sets[1]:
        raise ValueError("The two sources use different scenes")


def table(rows: list[dict]) -> list[str]:
    """Compare each decode with the stock reference for the same input."""
    info = rows[0]["settings"]
    fields = [
        "| Decoder | MAE | MAE on control | Bias | Edges × | Control × | Smooth edges | Control | Peak smooth color | Scene |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for level in ("stock", *EFFORTS):
        items = [row["efforts"]["high" if level == "stock" else level] for row in rows]
        direct = [e["direct"] for e in items]
        control = [e["control"] for e in items]

        def edges(group: list[dict], key: str) -> str:
            values = [r[key] for r in group if r.get("smooth_cells", 0)]
            return f"{mean(values):.2f}" if values else "—"

        if level == "stock":
            fields.append(
                f"| Stock | 0 | 0 | 0 | 1 | 1 | {edges(direct, 'stock_edges')} | {edges(control, 'stock_edges')} | 0 | — |"
            )
            continue
        peak, name = max(
            (
                (r["flat"]["magnitude"], row["settings"]["trial"]["name"])
                for r, row in zip(direct, rows, strict=True)
                if r["flat"]
            ),
            default=(0, "—"),
        )
        run = info["weights"][level]["run"][-4:]
        fields.append(
            f"| {run} {level.title()} | {mean(r['mae'] for r in direct):.2f} | {mean(r['mae'] for r in control):.2f} | {mean(r['bias'] for r in direct):.2f} | {mean(r['gradient_ratio'] for r in direct):.3f} | {mean(r['gradient_ratio'] for r in control):.3f} | {edges(direct, 'smooth_edges')} | {edges(control, 'smooth_edges')} | {peak:.2f} | {name} |"
        )
    return fields


def summary(data: dict) -> str:
    header = "Earlier CPU trials" if data["stage"] == "preview" else "Selected CUDA graphs"
    lines = [
        "# Taiga · Generated image checks",
        "",
        header
        + " in BF16. These are observations against a reference decode. There is no RGB target or patch FID for a text prompt.",
        "",
        "Compare each direct output with stock from the same sampled latent. The control uses a fresh native posterior mean of the clipped stock image. Reuse decoder seed 917 plus scene index. High and Medium use their packaged noise scales. Low is deterministic. HFF is off.",
        "",
        "Average across images in 0–255 levels. Bias averages the absolute channel-mean shifts. Edges × is the horizontal gradient RMS ratio to the matching stock decode. Smooth edges pool both axes within the same flat 16 × 16 cells in the two stock images, on saved PNGs. Peak smooth color is the largest local chromatic shift in a smooth region over all images. Check its location in the gallery. Each block uses its own stock reference.",
        "",
    ]
    for source, rows in data["rows"].items():
        s = rows[0]["settings"]
        lines += [
            "## " + NAMES[source],
            "",
            f"Noise scales are {s['weights']['high']['network']['noise']:g} for High and {s['weights']['medium']['network']['noise']:g} for Medium.",
            "",
            f"{len(rows)} images at {s['trial']['steps']} steps each. Mean RMS difference between the normalized sampler output and its re-encoding is {mean(row['reprojection_rms'] for row in rows):.3f}. Stock re-encoding changes RGB by {mean(r['stock_roundtrip']['mae'] for r in rows):.2f} MAE.",
            "",
        ]
        if source == "flux":
            lines += [
                f"Using the BF16 raw Klein VAE input instead of the normalized sampler path changes stock RGB by {mean(r['raw_pipeline']['mae'] for r in rows):.3f} MAE.",
                "",
            ]
            if data["stage"] == "selected":
                lines.extend(
                    [
                        "For Taiga, normalize the raw Klein output with each exported decoder and draw from the same noise. The first column measures the effect of the pipeline's BF16 latent transform. The other columns compare with stock on the corresponding input.",
                        "",
                        "| Effort | Raw vs normalized MAE | Raw vs raw stock MAE | Normalized vs normalized stock MAE |",
                        "|---|---:|---:|---:|",
                    ]
                )
                for level in EFFORTS:
                    values = [r["efforts"][level] for r in rows]
                    lines.append(
                        f"| {level.title()} | {mean(r['raw_pipeline']['mae'] for r in values):.3f} | {mean(r['raw_vs_native']['mae'] for r in values):.3f} | {mean(r['direct']['mae'] for r in values):.3f} |"
                    )
                lines.append("")
        small = [r for r in rows if r["settings"]["seed"] < 917 + 12]
        large = [r for r in rows if r["settings"]["seed"] >= 917 + 12]
        for label, subset in (("Near 1 MP", small), ("Larger frames", large)):
            if subset:
                lines += ["### " + label + f" · {len(subset)} images", "", *table(subset), ""]
        if not s["repeat"]:
            continue
        lines += [
            "### Same generator draw with a second decoder seed and with tiling",
            "",
            "Change the decoder seed to 6129 plus index on every image. Test 512-pixel cores on the first portrait and the four large images. Graph MAE compares captured and uncaptured optimized output. Tile MAE and max compare tiled and full uncaptured optimized output with matched noise.",
            "",
            "| Decoder | Seed MAE | Peak seed MAE | Graph MAE | Tile MAE | Tile max |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for level in EFFORTS:
            items = [r["efforts"][level] for r in rows]
            seeds = [r["repeat"]["mae"] for r in items if "repeat" in r] or [0]
            tiles = [r for r in items if "tiled" in r]
            lines.append(
                f"| {level.title()} | {mean(seeds):.3f} | {max(seeds):.3f} | {mean(r['uncaptured']['mae'] for r in tiles):.4f} | {mean(r['tiled']['mae'] for r in tiles):.4f} | {max(r['tile_max'] for r in tiles):.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def crossed(data: dict) -> tuple[str, dict]:
    """Validate the 14 additional scenes against the matched design and summarize contrasts."""
    extra = json.loads((PHASE / "generated_cross.json").read_bytes())
    if extra["stage"] != "selected" or extra["rows"].keys() != NAMES.keys():
        raise ValueError("Expected both final decoders")
    lines = [
        "## Generator seed check",
        "",
        "At each size three prompts share the same three generator seeds. Each generator contributes 18 draws, four reused from the first study and 14 additional draws. The decoder uses a different seed on every draw. Compare corresponding spatial locations across different prompts. Subtract the mean similarity over 18 different-seed pairs from the mean over nine matched pairs.",
        "",
        "The latent column measures this difference in cosine similarity for high-pass normalized codes. The other columns restrict both prompts to smooth stock regions. Color uses the local RGB deviation from stock after removing its gray and neighborhood means. Texture uses the difference in cell gradient strength. The control repeats each comparison after stock re-encoding. These are spatial associations. Inspect the original images to judge visibility.",
        "",
        "| Generator | Side | Effort | Latent | Color | Control color | Texture | Control texture | Peak smooth color | Scene |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    all_rows = {}
    for source, originals in data["rows"].items():
        added = extra["rows"][source]
        if len(added) != 14:
            raise ValueError("Missing additional samplings")
        all_rows[source] = originals + added
        rows = {r["settings"]["trial"]["name"]: r for r in all_rows[source]}
        if len(rows) != 30:
            raise ValueError("Expected independent generations")
        for i, row in enumerate(added, 16):
            info = row["settings"]
            if (
                info["weights"] != originals[0]["settings"]["weights"]
                or info["seed"] != 917 + i
                or info["second_seed"] != 6129 + i
                or not info["repeat"]
                or info["tiles"]
            ):
                raise ValueError((source, i))
        studies = json.loads((PHASE / f"imprint_{source}.json").read_bytes())
        if [s["size"] for s in studies] != [1024, 2048]:
            raise ValueError("Missing scale")
        visited = set()
        for study in studies:
            contrasts = study["contrasts"]
            observed = set()
            for item in study["draws"]:
                info = rows[item["scene"]]["settings"]
                draw = info["trial"]
                if (
                    info["seed"] != item["decoder_seed"]
                    or draw["sha256"] != item["sha256"]
                    or draw["seed"] != item["seed"]
                    or draw["height"] != study["size"]
                    or draw["width"] != study["size"]
                ):
                    raise ValueError("Mixed scene identity")
                observed.add((item["caption"], item["seed"]))
                visited.add(item["scene"])
            if observed != {
                (name, seed) for name in ("portrait", "type", "fog") for seed in (404, 7583, 99281)
            }:
                raise ValueError("Incomplete design")
            for level in EFFORTS:
                peak, name = max(
                    (item["peak"][level]["direct"]["magnitude"], item["scene"])
                    for item in study["draws"]
                )
                values = [
                    "latent",
                    level + "_chroma",
                    level + "_mean_chroma",
                    level + "_texture",
                    level + "_mean_texture",
                ]
                changes = " | ".join(f"{contrasts[key]['delta']:+.3f}" for key in values)
                lines.append(
                    f"| {NAMES[source]} | {study['size']} | {level.title()} | {changes} | {peak:.2f} | {name} |"
                )
        if len(visited) != 18 or not all(r["settings"]["trial"]["name"] in visited for r in added):
            raise ValueError("Missing seed check")
    lines.extend(shared_summary())
    return "\n".join(lines) + "\n", dict(rows=all_rows)


def shared_summary() -> list[str]:
    """Report same-position changes and their matched controls in absolute pixel units."""
    lines = [
        "",
        "## Strongest changes shared by two prompts",
        "",
        "Split each image into 16 × 16 cells. Keep cells smooth in both stock versions for both prompts. For color, maximize the smaller of two signed channel differences in local color error, in the same direction. For texture, use the smaller increase in edge RMS. Maximize over positions, then average the peaks over nine pairs with matching seeds and 18 with different seeds. Values are in RGB levels. Rank compares the difference of means with 36 relative seed relabelings.",
        "",
        "The last columns follow the single strongest same-seed pair and the same coordinates under each intervention. Report the smaller of the two changes in the original direction. Low has no second noise draw. The gallery links the two prompts and preserves their pixel positions.",
        "",
        "| Generator | Size | Effort | Change | Same | Other | Rank | Strongest | Re-encode | Redraw | Seed | Center x, y |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for source, name in NAMES.items():
        studies = json.loads((PHASE / f"imprint_{source}.json").read_bytes())
        for study in studies:
            for level in EFFORTS:
                for metric in ("chroma", "texture"):
                    result = study["shared"][level + "_" + metric]
                    values = result["maxima"]
                    matched = result["matched"]
                    if (
                        matched["seed_a"] != matched["seed_b"]
                        or matched["scene_a"] == matched["scene_b"]
                    ):
                        raise ValueError("Expected different captions with a shared seed")
                    repeat = f"{min(matched['repeat']):.2f}" if "repeat" in matched else "—"
                    lines.append(
                        f"| {name} | {study['size']} | {level.title()} | {metric.title()} | {values['same']:.2f} | {values['different']:.2f} | {values['rank']}/36 | {matched['value']:.2f} | {min(matched['control']):.2f} | {repeat} | {matched['seed_a']} | {matched['x']}, {matched['y']} |"
                    )
    return lines


def grain_contrast(data: dict) -> tuple[str, dict]:
    """Compare signed differences from stock for matched original and revised prompts."""
    from grain_prompts import PAIRS, SIZES

    added = json.loads((PHASE / "generated_grain.json").read_text())
    if added["stage"] != "selected" or set(added["rows"]) != set(NAMES):
        raise ValueError("Need the selected decoders for both generators")
    lines = [
        "## Does the request for grain matter?",
        "",
        "Repeat the portrait after removing only the words “soft film grain” from the final sentence. Use the same three generator seeds and the same Taiga seeds within each pair. A different caption can change pose or lighting. Compare each reconstruction against its own stock frame. Do not subtract pixels across prompts.",
        "",
        "Average within each size over three scenes. Measure the RMS of RGB first differences along both axes inside 16 × 16 cells that are smooth for both native views of the same image. Each Δ is Taiga minus the corresponding stock value in 0–255 levels. The next Δ uses independent decoder noise on the original generated code. The last Δ uses the native mean of the re-encoded stock image with the first decoder seed.",
        "",
        "| Generator | Side | Grain requested | Effort | Stock | Taiga | Δ | Redraw Δ | Control Δ |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    result = {}
    for source, rows in data["rows"].items():
        by_name = {r["settings"]["trial"]["name"]: r for r in rows}
        extra = added["rows"][source]
        if len(by_name) != 30 or len(extra) != len(PAIRS):
            raise ValueError("Missing original portrait or revised caption")
        groups = {}
        for (original, revised), row in zip(PAIRS, extra, strict=True):
            first = by_name[original.name]
            a, b = first["settings"], row["settings"]
            if any(
                a[k] != b[k]
                for k in ("weights", "device", "seed", "second_seed", "repeat", "stage")
            ):
                raise ValueError("Expected identical decoder and draws for each pair")
            if a["trial"]["sha256"] == b["trial"]["sha256"] or not b["repeat"] or b["tiles"]:
                raise ValueError("Unexpected sampling configuration")
            for t, scene in ((a["trial"], original), (b["trial"], revised)):
                if (
                    any(
                        t[k] != getattr(scene, k)
                        for k in ("width", "height", "name", "seed", "prompt")
                    )
                    or t["source"] != source
                    or t["revision"] != REVISIONS[source]
                ):
                    raise ValueError("Original seed or prompt changed")
            groups.setdefault((original.height, True), []).append(first)
            groups.setdefault((revised.height, False), []).append(row)
        for size in SIZES:
            for requested in (True, False):
                group = groups[size, requested]
                if len(group) != 3:
                    raise ValueError("Expected three matching seeds")
                for effort in EFFORTS:
                    metrics = [row["efforts"][effort] for row in group]
                    pairs = {}
                    for branch in (
                        ("direct", "control")
                        if effort == "low"
                        else ("direct", "repeat", "control")
                    ):
                        pair = [m[branch] for m in metrics]
                        if any(m.get("smooth_cells", 0) < 64 for m in pair):
                            raise ValueError("Too few flat cells to interpret the grain comparison")
                        pairs[branch] = tuple(
                            mean(p[key] for p in pair) for key in ("stock_edges", "smooth_edges")
                        )
                    ref, out = pairs["direct"]
                    prior, tuned = pairs["control"]
                    redraw = "—"
                    if "repeat" in pairs:
                        repeated, second = pairs["repeat"]
                        if abs(out - repeated) > 1e-7:
                            raise ValueError("Repeat reference must match the original Taiga image")
                        redraw = f"{second - ref:+.2f}"
                    lines.append(
                        f"| {NAMES[source]} | {size} | {'Yes' if requested else 'No'} | {effort.title()} | {ref:.2f} | {out:.2f} | {out - ref:+.2f} | {redraw} | {tuned - prior:+.2f} |"
                    )
        result[source] = rows + extra
    return "\n".join(lines) + "\n", dict(rows=result)


def inputs(data: dict, target: Path) -> None:
    """Archive only sampler outputs and provenance, excluding supplied model weights."""
    pending = target.with_suffix(".part")
    inventory = {}
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for source, rows in data["rows"].items():
            for row in rows:
                settings = row["settings"]
                trial = settings["trial"]
                key = f"{source}/latents/{trial['name']}.safetensors"
                if key in inventory or trial["source"] != source:
                    raise ValueError(f"Repeated or mismatched sample {key}")
                payload = (OUTPUT / "generated" / key).read_bytes()
                if hashlib.sha256(payload).hexdigest() != trial["sha256"]:
                    raise ValueError(key)
                inventory[key] = dict(**trial, decoder_seed=settings["seed"])
                archive.writestr(key, payload)
        archive.writestr(
            "manifest.json", json.dumps(inventory, indent=2, ensure_ascii=False) + "\n"
        )
        archive.writestr(
            "README.md",
            """# Taiga · text-to-image sampler outputs

These are fixed decoder test vectors. The prompts, seeds, model
revisions, software versions and file hashes are in manifest.json.
The two generators ran independently. There is no target RGB.
The first 12 cases per generator are near one megapixel. Four
larger cases reuse prompts and generator seeds on larger canvases.
Files starting with cross_ are additional prompt and seed matches
if the larger study is included. Files starting with clean_ remove
only the final request for soft film grain from the portrait prompt.
Files starting with border_ are optional extra 1056 × 1056 draws
for the partial-window tests. Use the default boundary masking.
Keep these test inputs separate from training and selection.

Use the codes tensor directly with its matching Taiga decoder.
It is already normalized. The raw tensor supplied for FLUX.2
is the same sample after the pipeline's BF16 affine.
Use the runtime and model files from the same Taiga release.
For instance, from the runtime directory with the models and
the extracted flux and h3 folders beside decode.py, run

```bash
python -I decode.py taiga_flux_v1_high_bf16.safetensors flux/latents/portrait.safetensors --key codes --layout normalized --graph --seed 917 --name klein
python -I decode.py taiga_h3_v1_high_bf16.safetensors h3/latents/portrait.safetensors --key codes --layout normalized --graph --seed 917 --name minimax
```

For the STDev check, place flux and h3 inside
outputs/analysis/ar12_taiga/generated. See the AR12 instructions
for the original versions and CUDA graphs. Arithmetic and noise
can differ between devices and kernels.
""",
        )
    with ZipFile(pending) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(inventory) + 2:
            raise ValueError("Incomplete archive")
    pending.replace(target)
    print(target, target.stat().st_size)


def extra_inputs(data: dict) -> dict:
    """Include the eight additional generator inputs without changing the main study size."""
    all_rows = {}
    for source, rows in data["rows"].items():
        study = json.loads((PHASE / f"borders_draws_{source}_masked.json").read_bytes())
        extras = [item["trial"] for item in study["rows"] if item["name"].startswith("border_")]
        if (
            not study.get("mask_partial")
            or len(extras) != 4
            or study["source"] != source
            or study["weights"] != rows[0]["settings"]["weights"]
        ):
            raise ValueError("Check the additional generator draws")
        for image in extras:
            trial = image["settings"]["trial"]
            if (trial["height"], trial["width"]) != (1056, 1056):
                raise ValueError(trial["name"])
            if trial["revision"] != REVISIONS[source]:
                raise ValueError("Generator revision changed")
        all_rows[source] = rows + extras
    return dict(rows=all_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--with-cross", action="store_true")
    parser.add_argument("--with-grain", action="store_true")
    parser.add_argument("--with-noise", action="store_true")
    parser.add_argument("--with-borders", action="store_true")
    args = parser.parse_args()
    if args.with_borders and not args.inputs:
        parser.error("--with-borders adds the 1056² samples to an --inputs archive")
    suffix = "_preview" if args.preview else ""
    data = json.loads((PHASE / f"generated{suffix}.json").read_bytes())
    validate(data, args.preview)
    content = summary(data)
    if args.with_cross:
        if args.preview:
            parser.error("Use the final selection with the crossed design")
        addition, data = crossed(data)
        content += "\n" + addition
    if args.with_grain:
        if not args.with_cross:
            parser.error("Use --with-cross to include all original portraits")
        addition, data = grain_contrast(data)
        content += "\n" + addition
    if args.with_noise:
        content += "\n" + noise_summary("preview" if args.preview else "selected")
    print(content)
    if args.write:
        (OUTPUT / f"taiga_generated_scores{suffix}.md").write_text(content)
    if args.inputs:
        if args.preview:
            parser.error("Use the complete suite when archiving latents")
        inputs(extra_inputs(data) if args.with_borders else data, args.inputs)


if __name__ == "__main__":
    main()
