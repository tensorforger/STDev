"""Merge completed AR12 measurements and render a portable offline dashboard."""

import argparse
import fcntl
import json
import math
import re
import statistics
from datetime import UTC, datetime
from pathlib import Path

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)
from stdev.pipelines.taiga.recipe import incompatibility

PHASE = "ar12_taiga"
SOURCE = RESEARCH_DIRECTORY / PHASE
BENCHMARK = "axis_v1_1k_taiga"
ARCHIVE = SOURCE / "results.json"
TRAINING = SOURCE / "training.json"
PAIRED = SOURCE / "paired.json"
TILING = SOURCE / "tiling.json"
PHOTOS = SOURCE / "photos.json"
HOST_STATE = SOURCE / "host_state.json"
TIMING = SOURCE / "timing.json"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE
TEMPLATE = Path(__file__).with_name("viewer.html")
LABELS = {
    "h3_stock": "MiniMax • stock",
    "h3_ostris": "Ostris",
    "h3_pruna": "Pruna P-H3",
    "h3_taeh3": "TAEH3",
    "h3_kijai": "Kijai • 512 preview",
    "h3_mamad": "Mamad8",
    "h3_500k": "Single Frame 500K",
    "h3_dully": "Dully • seamless",
    "h3_crisp": "CrispVAE • still",
    "h3_sol_single": "Sol-H3 • single",
    "h3_sol": "Sol-H3 • repeat 5",
    "h3_video": "H3 video • repeat 5",
    "h3_mt": "Lovart MT • repeat 5",
    "flux_stock": "BFL • stock",
    "flux_small": "BFL Small",
    "flux_moss_sft": "OpenMOSS SFT",
    "flux_taef2": "TAEF2",
    "flux_fal": "fal • tiny",
    "flux_academia": "AcademiaSD",
    "flux_anime": "Cabal • anime",
    "flux_hdr": "Felldude • HDR",
    "flux_colorfix": "ColorFix",
    "flux_mossfet": "MOSSFET",
    "flux_mossfet_v2": "MOSSFET v2",
    "flux_mossfet_pruned": "MOSSFET v2 pruned",
    "flux_capacitor": "Capacitor • 1",
}


def label(row: dict) -> str:
    """Readable decoder name, with the complete route available in the detail panel."""
    name = row["name"]
    if name in LABELS:
        return LABELS[name]
    if name.startswith("flux_capacitor_"):
        return "Capacitor • " + name.split("_")[-1]
    if "_ay_" in name:
        _, _, kind, effort = name.split("_")
        kind = {
            "two": "2 steps",
            "1step": "1 step",
            "base": "4 steps",
            "quality": "502M · zero",
            "quality1": "502M · unit",
            "flow": "502M · pilot",
            "zero": "4 steps · zero",
            "100": "103M RF",
            "20": "20M",
            "rf": "RF",
        }.get(kind, kind)
        return f"Ay {effort} • {kind}"
    if name.startswith("h3_flux_"):
        _, _, steps, decoder = name.split("_")
        return f"FLUX {decoder} • {steps}×"
    return row.get("label", name)


def fidelity(row: dict, name: str, previous: dict) -> None:
    """Attach optional paired distances only to the Axis reconstruction whose PSNR was verified."""
    fields = ("alex_lpips", "color_shift_32")
    texture = (
        "phase_rms_levels",
        "boundary_ratio_16",
        "boundary_ratio_64",
        "flat_rms_levels",
        "flat_truth_rms_levels",
    )
    if all(key in row for key in fields):
        return
    if all(key in previous for key in fields):
        row.update({key: previous[key] for key in fields + texture if key in previous})
        return
    folder = OUTPUT / "confirmation" / BENCHMARK
    file = folder / "fidelity" / (name + ".safetensors")
    if not file.is_file():
        return
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import load_file

    values = load_file(file)
    with safe_open(folder / (name + ".safetensors"), framework="numpy") as original:
        reference = original.get_tensor("psnr")
    if reference.shape != (1000,) or abs(reference.mean() - row["psnr"]) >= 0.001:
        raise ValueError(f"Incorrect full-reference match for {name}")
    np.testing.assert_allclose(reference, values["psnr"], atol=1e-5, rtol=0)
    if "phase_error" in values:
        with safe_open(file, framework="numpy") as companion:
            summaries = json.loads(companion.metadata()["texture"])
        if set(summaries) != set(texture) or not all(
            math.isfinite(value) and value >= 0 for value in summaries.values()
        ):
            raise ValueError(f"Invalid phase or texture summary for {name}")
        for field in texture:
            row.setdefault(field, round(summaries[field], 7))
    for field in fields:
        metric = values[field]
        if metric.shape != (1000,) or not np.isfinite(metric).all() or metric.mean() <= 0:
            raise ValueError((name, field))
        row[field] = round(float(metric.mean(dtype=np.float64)), 7)


def sensitivity(row: dict, previous: dict) -> None:
    """Keep first-order image sampling errors alongside eligible original Axis scores."""
    name = row.get("paired_name")
    if row["key"] in ("h3_stock", "flux_stock"):
        name = row["key"] + "_917"
    if not name:
        return
    fidelity(row, name, previous)
    if "patch_fid_image_se" in previous:
        for key in ("patch_fid_image_se", "psnr_image_se"):
            row[key] = previous[key]
        return
    file = OUTPUT / "confirmation" / BENCHMARK / "influence" / (name + ".safetensors")
    if not file.is_file():
        return
    from safetensors.numpy import load_file

    arrays = load_file(file)
    if arrays["ridge"][0] != 0:
        return
    if (
        abs(arrays["patch_fid"][0] - row["patch_fid"]) >= 0.001
        or abs(arrays["psnr"].mean() - row["psnr"]) >= 0.001
    ):
        raise ValueError(f"Incorrect sensitivity match for {name}")
    for key, field in [("patch_fid", "influence"), ("psnr", "psnr")]:
        values = arrays[field]
        if values.shape != (1000,):
            raise ValueError(name)
        row[key + "_image_se"] = round(float(values.std(ddof=1)) / math.sqrt(len(values)), 7)


def collect() -> list[dict]:
    """Validate the protocol and append new scores. Independent replays keep separate keys."""
    existing = json.loads(ARCHIVE.read_text()) if ARCHIVE.exists() else []
    rows = {item["key"]: item for item in existing}
    references = BENCHMARK_OUTPUTS_DIRECTORY / BENCHMARK
    runs = RESEARCH_OUTPUTS_DIRECTORY / PHASE
    files = list(references.glob("reference_*/**/metrics.json"))
    files.extend(runs.glob("run_*/benchmark/**/metrics.json"))
    for file in sorted(files):
        row = json.loads(file.read_text())
        if row["count"] != 1000 or row["dataset"] != BENCHMARK or row["hff"] is not None:
            raise ValueError(f"Incompatible score in {file}")
        parent = (
            references / ("reference_" + row["name"])
            if row["reference"]
            else runs / row["name"] / "benchmark"
        )
        suffix = file.parent.relative_to(parent).as_posix()
        key = row["name"] + ("/" + suffix if suffix != "." else "")
        if suffix.startswith("minute_") and not row["reference"]:
            checkpoint = suffix.split("/")[0].removesuffix("_ema")
            summary_file = parent.parent / "training.json"
            if not summary_file.exists():
                summary_file = parent.parent / "checkpoints" / f"{checkpoint}.json"
            summary = json.loads(summary_file.read_text())
            (event,) = (item for item in summary["snapshots"] if item["name"] == checkpoint)
            row.update(training_seconds=event["seconds"], steps=event["steps"])
        row.pop("times_ms", None)
        item = {k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()}
        item.update(key=key, label=label(row), variant=suffix if suffix != "." else "")
        if key in rows and rows[key]["patch_fid"] != item["patch_fid"]:
            raise ValueError(f"Retain the old result and use --repeat for {key}")
        sensitivity(item, rows.get(key, {}))
        rows[key] = item
    return sorted(rows.values(), key=lambda item: (item["reference"] is False, item["key"]))


def provenance(rows: list[dict]) -> dict[str, list[dict]]:
    """Associate benchmark keys with source links and immutable revisions from the inventory."""
    text = (SOURCE / "references.md").read_text()
    entries = {}
    for line in text.splitlines():
        if not line.startswith(("| h3_", "| flux_")):
            continue
        columns = [value.strip() for value in line.strip("|").split("|")]
        keys, title = columns[:2]
        link = re.fullmatch(r"\[([^]]+)]\((https://(?:huggingface.co|github.com)/[^)]+)\)", title)
        for key in keys.split(", "):
            if link:
                entries[key] = dict(name=link[1], url=link[2], revision=columns[2])
            elif title.startswith("ayvae_flux_v1_"):
                entries[key] = dict(name=title, revision="Project checkpoint")
            elif "ayvae_flux_v1_{" in title:
                entries[key] = dict(name="ayvae_flux_v1_" + key.split("_")[2], revision=columns[2])
    ay = re.search(r"\[AyVAE-2D]\((https://huggingface.co/[^)]+)\)", text)
    if ay is None:
        raise ValueError("The AyVAE readout is missing from the decoder inventory")
    result = {}
    for row in rows:
        if not row["reference"]:
            continue
        name = row["name"]
        key = max(
            (k for k in entries if k == name or k.endswith("*") and name.startswith(k[:-1])),
            key=len,
            default=None,
        )
        if key is None:
            raise ValueError(f"Add the reference {name} to references.md")
        sources = [entries[key]]
        if "_ay_" in name:
            sources.append(dict(name="AyVAE-2D", url=ay[1], revision="RGB readout"))
        if name.startswith("h3_flux_"):
            sources.append(entries["flux_" + name.split("_")[-1]])
        result[name] = sources
    return result


def saved_progress(tracked: list[dict], rows: list[dict]) -> list[dict]:
    """Show only durable training state, including checkpoints awaiting their first evaluation."""
    completed = {row["key"] for row in rows}
    records = []
    for plan in tracked:
        name = plan["name"]
        if not re.fullmatch(r"run_\d{4}", name) or plan["source"] not in {"h3", "flux"}:
            raise ValueError(name)
        folder = RESEARCH_OUTPUTS_DIRECTORY / PHASE / name
        started = folder / "plan.json"
        entry = dict(plan, stage="Queued", saved=0, steps=0, pixels=0)
        if started.exists():
            actual = json.loads(started.read_bytes())
            if actual["source"] != plan["source"] or actual["seconds"] != plan["seconds"]:
                raise ValueError("Saved progress does not match its training plan")
            entry.update(stage="Started")
            final = folder / "training.json"
            record = final if final.exists() else folder / "progress.json"
            if record.exists():
                saved = json.loads(record.read_bytes())
                entry.update(
                    saved=round(saved["seconds"]), steps=saved["steps"], pixels=saved["pixels"]
                )
                stage = "Saved"
                if record == final:
                    stage = "Stopped" if saved.get("stopped") else "Trained"
                entry["stage"] = "Scored" if name in completed else stage
        records.append(entry)
    return records


def histories(rows: list[dict]) -> dict[str, dict]:
    """Archive completed stage costs and actual training sources for portable lineage comparisons."""
    stages = json.loads(TRAINING.read_text()) if TRAINING.exists() else {}
    names = {r["name"] for r in rows if not r["reference"] and r.get("steps", 0)}
    for name in sorted(names):
        if name in stages and "pixels" in stages[name] and not stages[name].get("training"):
            continue
        path = RESEARCH_OUTPUTS_DIRECTORY / PHASE / name
        finished = (path / "training.json").exists()
        record = path / ("training.json" if finished else "progress.json")
        if not record.exists():
            continue
        result = json.loads(record.read_text())
        plan = json.loads((path / "plan.json").read_text())
        fields = (
            "initial",
            "parent",
            "trainer",
            "architecture",
            "rate",
            "batch",
            "crop",
            "warmup",
            "perceptual",
            "gram",
            "seed",
            "checkpoint",
            "options",
            "network",
        )
        item = {field: plan[field] for field in fields}
        sources = result.get("samples_per_source", {"photos": result["samples"]})
        if sum(sources.values()) != result["samples"]:
            raise ValueError(f"Inconsistent source counts for {name}")
        stages[name] = dict(
            **item,
            seconds=round(result["seconds"], 2),
            peak_gib=round(result["peak_gib"], 2),
            samples=result["samples"],
            pixels=result.get("pixels", result["samples"] * plan["crop"] ** 2),
            sources=sources,
            snapshots={
                row["name"]: round(row["seconds"], 2) for row in result.get("snapshots", [])
            },
            geometries=result.get("updates_per_geometry", {}),
        )
        if not finished:
            stages[name]["training"] = True
    if stages:
        content = [
            json.dumps(name) + ":" + json.dumps(item, allow_nan=False)
            for name, item in sorted(stages.items())
        ]
        write(TRAINING, "{\n" + ",\n".join(content) + "\n}\n")
    return stages


def paired_checks() -> list[dict]:
    """Keep full-image sampling units and separate new-dataset or different-seed checks."""
    saved = json.loads(PAIRED.read_text()) if PAIRED.exists() else []
    records = {(r["dataset"], r["first"], r["second"]): r for r in saved}
    for path in sorted((OUTPUT / "confirmation").glob("*/influence/*_to_*.json")):
        summary = json.loads(path.read_text())
        dataset = path.parent.parent
        if summary["dataset"] != dataset.name or summary["images"] != 1000:
            raise ValueError(path)
        first, second = [
            json.loads((dataset / (summary[key] + ".json")).read_text())
            for key in ("first", "second")
        ]
        for replay in (first, second):
            if (
                replay["source"] != first["source"]
                or replay["dataset"] != dataset.name
                or replay["count"] != 1000
                or replay["hff"] is not None
            ):
                raise ValueError(path)
            replay.pop("times_ms", None)
        if abs(second["patch_fid"] - first["patch_fid"] - summary["patch_fid_difference"]) > 0.002:
            raise ValueError(f"Inconsistent paired score in {path}")
        item = dict(**summary, source=first["source"], baseline=first, candidate=second)
        key = (dataset.name, summary["first"], summary["second"])
        details = dataset / "strata" / path.name
        strata = (
            json.loads(details.read_bytes())
            if details.is_file()
            else records.get(key, {}).get("strata")
        )
        if strata is not None:
            if (
                [row["group"] for row in strata] != list(range(6))
                or [row["count"] for row in strata] != [1000, 200, 200, 200, 200, 200]
                or abs(strata[0]["delta_db"] - summary["psnr_difference"]) > 1e-5
                or abs(strata[0]["psnr_win"] - summary["psnr_improved_fraction"]) > 1e-5
            ):
                raise ValueError(f"Inconsistent paired texture groups for {path.name}")
            item["strata"] = strata
        records[key] = item
    checks = [records[key] for key in sorted(records)]
    if checks:
        lines = [json.dumps(item, ensure_ascii=False, allow_nan=False) for item in checks]
        write(PAIRED, "[\n" + ",\n".join(lines) + "\n]\n")
    return checks


def timing_checks() -> list[dict]:
    """Preserve shuffled comparisons on a single GPU without adding rows to the frontier."""
    records = json.loads(TIMING.read_text()) if TIMING.exists() else {}
    for path in sorted((OUTPUT / "timing").glob("*.json")):
        item = json.loads(path.read_text())
        source = item["source"]
        if (
            item["dataset"] != BENCHMARK
            or item["hff"] is not None
            or not path.stem.startswith(source + "_")
            or source + "_stock" not in item["results"]
            or not item["orders"]
            or any(sorted(order) != sorted(item["results"]) for order in item["orders"])
        ):
            raise ValueError(path)
        item["series"] = path.stem.removeprefix(source + "_")
        for method, measurement in item["results"].items():
            times = [value for block in measurement.pop("blocks") for value in block["times_ms"]]
            if (
                len(times) != measurement["calls"]
                or len(times) != 31 * len(item["orders"])
                or len(measurement["block_medians"]) != len(item["orders"])
                or not all(math.isfinite(x) and x > 0 for x in times)
                or not math.isclose(statistics.median(times), measurement["median_ms"])
            ):
                raise ValueError((path, method))
        if records.get(path.stem, item) != item:
            raise ValueError(f"Retain the previous latency comparison at {path}")
        records[path.stem] = item
    if records:
        write(TIMING, json.dumps(records, indent=2, allow_nan=False) + "\n")
    return list(records.values())


def tiling_checks() -> list[dict]:
    """Preserve peak allocation, elapsed time and reference errors on large rectangular frames."""
    records = json.loads(TILING.read_text()) if TILING.exists() else {}
    for path in sorted((OUTPUT / "uhd").glob("*.json")):
        item = json.loads(path.read_text())
        if path.stem.startswith("mosaic_"):
            if item["height"] * item["width"] != 7680 * 4320 or not item["calls"]:
                raise ValueError(path)
            item["repeats"] = len(item.pop("calls"))
        elif path.stem.startswith("run_"):
            if len(item.pop("rows")) != item["count"] * len(item["summary"]):
                raise ValueError(path)
            item["run"] = f"run_{item['number']:04d}"
        else:
            continue
        if records.get(path.stem, item) != item:
            raise ValueError(f"Retain the previous large-image measurement at {path}")
        records[path.stem] = item
    if records:
        records = dict(sorted(records.items()))
        write(TILING, json.dumps(records, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return [row | {"measurement": key} for key, row in records.items()]


def photo_psnr(test: dict, core: int | None = None) -> list[float]:
    """Validate one measurement per photograph in the native order, including both orientations."""
    rows = sorted((r for r in test["rows"] if r.get("core") == core), key=lambda r: r["index"])
    values = [entry["psnr"] for entry in rows]
    summary = test["summary"] if core is None else test["summary"][str(core)]
    if (
        test["count"] != 16
        or [row["index"] for row in rows] != list(range(16))
        or not all(math.isfinite(x) for x in values)
        or not math.isclose(statistics.mean(values), summary["psnr"])
        or test["precision"] != "bfloat16"
        or test["device"] != "cpu"
    ):
        raise ValueError("Inconsistent 4K native comparison")
    return values


def photo_checks() -> dict:
    """Attach paired comparisons to the 16-image checks only, separate from the tiling errors."""
    records = json.loads(PHOTOS.read_bytes()) if PHOTOS.exists() else {"stock": {}, "pairs": {}}
    folder = OUTPUT / "uhd"
    for path in sorted(folder.glob("native_*.json")):
        item = json.loads(path.read_bytes())
        source = item["source"]
        if (
            source not in ("flux", "h3")
            or item["reference"] != source + "_stock"
            or item["hff"] is not None
            or len(item["manifest"]) != 64
            or path.stem != "native_" + source
            or records["stock"].get(source, item) != item
        ):
            raise ValueError(path)
        photo_psnr(item)
        records["stock"][source] = item
    if len({r["manifest"] for r in records["stock"].values()}) > 1:
        raise ValueError("4K native controls must use the same images")
    for path in sorted(folder.glob("run_*_cpu_16_*.json")):
        trial = json.loads(path.read_bytes())
        source = trial["source"]
        stock = records["stock"].get(source)
        if not stock or not trial.get("manifest") or not trial.get("sha256"):
            continue
        if trial["manifest"] != stock["manifest"] or trial["first_seed"] != 917:
            raise ValueError(path)
        baseline = photo_psnr(stock)
        result = dict(source=source, sha256=trial["sha256"], run=f"run_{trial['number']:04d}")
        for core in trial["summary"]:
            values = photo_psnr(trial, int(core))
            changes = [a - b for a, b in zip(values, baseline, strict=True)]
            result[core] = dict(
                psnr=statistics.mean(values),
                delta=statistics.mean(changes),
                se=statistics.stdev(changes) / math.sqrt(len(changes)),
                wins=sum(x > 0 for x in changes),
            )
        if records["pairs"].get(path.stem, result) != result:
            raise ValueError(path)
        records["pairs"][path.stem] = result
    if records["stock"]:
        write(PHOTOS, json.dumps(records, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return records


def host_checks() -> list[dict]:
    """Keep CPU-resident trials separate from the 16-photo tiled checks."""
    records = json.loads(HOST_STATE.read_text()) if HOST_STATE.exists() else {}
    for path in sorted((OUTPUT / "fusion").glob("state_run_*.json")):
        item = json.loads(path.read_bytes())
        if "8k" not in item:
            continue
        for size, area in (("4k", 3840 * 2160), ("8k", 7680 * 4320)):
            stats = item[size]
            calls = item[size + "_calls"]
            if (
                stats["height"] * stats["width"] != area
                or len(calls) != item["repeats"]
                or not all(math.isfinite(v) for v in stats.values())
                or stats["allocated_mib"] != max(call["allocated_mib"] for call in calls)
                or stats["workspace_mib"] != max(call["workspace_mib"] for call in calls)
                or stats["latency_ms"] != statistics.median(call["latency_ms"] for call in calls)
            ):
                raise ValueError(f"Inconsistent CPU-resident trial {path}")
        if records.get(path.stem, item) != item:
            raise ValueError(f"Retain the previous CPU-resident measurement at {path}")
        records[path.stem] = item
    if records:
        records = dict(sorted(records.items()))
        write(HOST_STATE, json.dumps(records, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return list(records.values())


def write(path: Path, value: str) -> None:
    """Keep a readable complete snapshot during refreshes."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(value)
    temporary.replace(path)


def validate_document(document: str) -> None:
    """Give Live Server a single reload insertion point outside scripts and chart markup."""
    lower = document.lower()
    if (
        lower.count("</body>") != 1
        or "</svg>" in lower
        or lower.rfind("</script>") > lower.index("</body>")
        or "__taiga_data__" in lower
    ):
        raise ValueError(
            "Use an explicit body and escape inline SVG closing tags in the chart code"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--copy", type=Path, help="Additional destination for the portable viewer")
    arguments = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = collect()
        write(
            ARCHIVE,
            "[\n"
            + ",\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows)
            + "\n]\n",
        )
        data = json.loads((SOURCE / "status.json").read_text())
        if (OUTPUT / "generated.html").is_file():
            for record in ("generated.json", "generated_preview.json"):
                samples = SOURCE / record
                if samples.is_file():
                    scenes = json.loads(samples.read_text())
                    data["samples"] = dict(
                        stage=scenes["stage"],
                        counts={key: len(value) for key, value in scenes["rows"].items()},
                    )
                    break
        index = OUTPUT / "generated_index.json"
        if "samples" in data and index.exists():
            available = json.loads(index.read_bytes())
            if available["stage"] == data["samples"]["stage"]:
                data["samples"] = available
        for name in ("photo_spots", "photo_spots_preview"):
            if (OUTPUT / (name + ".html")).is_file():
                data["spots"] = name
                break
        if all((OUTPUT / name).is_file() for name in ("borders.html", "borders.js")):
            data["borders"] = True
        if all((OUTPUT / name).is_file() for name in ("tile_crops.html", "tile_crops.js")):
            data["tile_crops"] = True
        if (SOURCE / "outcomes.json").is_file():
            data["outcomes"] = json.loads((SOURCE / "outcomes.json").read_bytes())
            comparisons = [
                ("taiga_flux_persistent.png", "Seven FLUX.2 PSNR losses"),
                ("taiga_flux_extremes.png", "FLUX.2 detail and color"),
                ("taiga_h3_extremes.png", "H3 detail and color"),
            ]
            data["examples"] = [
                dict(filename=name, title=title)
                for name, title in comparisons
                if (OUTPUT / name).is_file()
            ]
        effects = SOURCE / "effects.json"
        if effects.is_file():
            data["effects"] = json.loads(effects.read_text())
        manifest = SOURCE / "artifacts.json"
        if manifest.is_file():
            data["packages"] = [
                {
                    key: item[key]
                    for key in ("source", "effort", "run", "filename", "sha256", "bytes")
                }
                for item in json.loads(manifest.read_text())
                if item["kind"] == "decoder"
            ]
        if data.get("selections") and len(data.get("packages", [])) == 6:
            documents = []
            for filename, title in [
                ("taiga_training_path.md", "Training path"),
                ("taiga_scores.md", "Quality and speed"),
                ("taiga_generated_scores.md", "Generation checks"),
                ("taiga_outcomes.md", "Per-image results"),
            ]:
                path = OUTPUT / filename
                if path.is_file():
                    documents.append(dict(filename=filename, title=title, body=path.read_text()))
            hashes = "".join(
                item["sha256"] + "  " + item["filename"] + "\n" for item in data["packages"]
            )
            documents.append(
                dict(filename="taiga_weights.sha256", title="Weight checksums", body=hashes)
            )
            data["documents"] = documents
        data.update(
            rows=rows,
            savedStages=saved_progress(data.pop("tracking", []), rows),
            sources=provenance(rows),
            training=histories(rows),
            checks=paired_checks(),
            timing=timing_checks(),
            tiling=tiling_checks(),
            photos=photo_checks(),
            host=host_checks(),
            updated=datetime.now(UTC).strftime("%d %b %Y · %H:%M UTC"),
        )
        for stage in data["training"].values():
            stage["portable"] = (
                incompatibility(
                    stage["trainer"], stage["perceptual"], stage["gram"], stage["options"]
                )
                is None
            )
        payload = json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c")
        document = TEMPLATE.read_text().replace("__TAIGA_DATA__", payload)
        validate_document(document)
        path = OUTPUT / "taiga.html"
        write(path, document)
        if arguments.copy:
            write(arguments.copy, document)
        print(f"{len(rows)} complete rows → {path}")


if __name__ == "__main__":
    main()
