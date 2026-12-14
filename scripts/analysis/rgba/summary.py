"""Join the finished AR10 diagnostics by weight digest, without inventing a combined score."""

import argparse
import ast
import csv
import json
import re
import sys
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from compare import DESTINATION, folder

REFS = ("conversion", "0133", "oracle", "ming")
EXPERIMENTS = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba"
ANALYSIS = ANALYSIS_OUTPUTS_DIRECTORY / "rgba"


def read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def constants(name: str) -> dict:
    """Extract scalar and tuple configuration, without importing run-specific dependencies."""
    if name in REFS:
        return {}
    module = ast.parse(
        (RESEARCH_DIRECTORY / "ar10_rgba" / "runs" / ("run_" + name + ".py")).read_text()
    )
    values = {}
    for entry in module.body:
        if isinstance(entry, ast.Assign) and isinstance(entry.targets[0], ast.Name):
            key = entry.targets[0].id
            if key.isupper() and key != "TAGS":
                try:
                    values[key] = ast.literal_eval(entry.value)
                except (ValueError, TypeError):
                    continue
    return values


def flatten(values: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in values.items():
        name = prefix + key
        if isinstance(value, dict):
            result.update(flatten(value, name + "_"))
        elif isinstance(value, (int, float, str)):
            result[name] = value
    return result


def describe(name: str) -> tuple[dict, list[dict]]:
    path = folder(name)
    report = read(path / "metrics.json")
    assert report and report["settings"]["dtype"] == "bf16" and report["settings"]["hff"] is None
    data = report["rgba"]["metrics"]
    options = constants(name)
    row = dict(
        name=name,
        channels=report["channels"],
        parameters=report["parameters"],
        weights=report["settings"]["weights"],
        composite_fid=data["native"]["composite_patch_fid"],
        axis_patch_fid=report["quality"]["patch_fid"],
        decode_ms=report["speed"]["decode"]["latency_ms_mean"],
        encode_ms=report["speed"]["encode"]["latency_ms_mean"],
    )
    row.update(flatten(report["quality"], "axis_"))
    row.update(flatten(report["opacity"], "opaque_"))
    row.update(flatten(data))
    row.update({"config_" + k: v for k, v in options.items()})
    if name not in REFS:
        train = read(path.parent / "train.json")
        for key in ("seconds", "steps", "samples", "peak_gb"):
            row[key] = train.get(key)
        for key in ("initial", "parameters", "final"):
            row.update(flatten(train.get(key, {}), "train_" + key + "_"))
        if train.get("snapshots"):
            row.update(flatten(train["snapshots"][0], "snapshot_"))
        matched = read(path.parent / "benchmark_matched" / "paired" / "metrics.json")
        if matched:
            assert matched["settings"]["transparent"] == report["settings"]["transparent"]
            row.update(flatten(matched["rgba"]["metrics"], "matched_"))
            replay = read(ANALYSIS / "at_updates" / (name + ".json"))
            if replay:
                assert replay["weights"] == matched["settings"]["weights"]
                assert train["snapshots"][0]["batch"] == replay["batch"]
                row["matched_full_composite_fid"] = replay["fid"]
                row["matched_full_alpha_mae"] = replay["alpha_mae"]
    comp = read(ANALYSIS / "composition" / (name + ".json"))
    if comp:
        assert comp["settings"] == report["settings"]
        row.update(flatten(comp["groups"], "decomposition_"))
    for diagnostic, keys in [
        ("strokes", ("groups",)),
        ("translucency", ("groups",)),
        ("cues", ("results",)),
        ("attribution", ("conditions",)),
    ]:
        record = read(ANALYSIS / diagnostic / (name + ".json"))
        if record:
            assert record["settings"] == report["settings"]
            for key in keys:
                row.update(flatten(record[key], diagnostic + "_"))
    alias = "full" if name == "0133" else name
    response = read(ANALYSIS / "response" / "full" / (alias + ".json"))
    if response:
        assert name in REFS or response["weights"] == row["weights"]
        for kind, values in [("first", response["kl"][:32]), ("additional", response["kl"][32:])]:
            if values:
                row["response_kl_" + kind] = sum(values) / len(values)
        row.update(flatten(response.get("encoder", {}), "response_encoder_"))
        row.update(flatten(response.get("decoder", {}), "response_decoder_"))
        row.update(flatten(response["locality"], "response_local_"))
        for case, groups in response["metrics"].items():
            for group in ("native", "photo", "grid"):
                row.update(flatten(groups[group], "response_" + case + "_" + group + "_"))
        for level, record in response["planes"].items():
            row["worst_plane_mae_" + level] = max(record["mae"])
            row["worst_plane_maximum_" + level] = max(record["maximum"])
    trials = []
    for path in sorted((EXPERIMENTS / "learnability").glob("*/*/" + alias + "*/metrics.json")):
        record = read(path)
        if record["vae"] != alias:
            continue
        assert name in REFS or record["weights"] == row["weights"]
        for key in ("matched", "timed"):
            point = record["training"]["points"][key]
            result = record["results"][key]
            trial = dict(
                name=name,
                task=record["task"],
                seed=record["seed"],
                channels=record["data"]["channels"],
                run=path.parent.name,
                checkpoint=key,
                weights=record["weights"],
                steps=point["steps"],
                seconds=point["seconds"],
                draw=point["draw"],
                trunk=record["training"]["trunk"],
                parameters=record["training"]["parameters"],
            )
            trial.update(flatten(record.get("reconstruction", {}), "reconstruction_"))
            trial.update(flatten(result, "generated_"))
            trials.append(trial)
            if path.parent.name == alias and record["seed"] == 910 and key == "matched":
                for metric in ("fid", "kid", "alpha_fid", "alpha_kid", "class_accuracy", "leakage"):
                    if metric in result:
                        row[record["task"] + "_" + metric] = result[metric]
    return row, trials


def save(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    path = DESTINATION / (name + ".csv")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    if args.save:
        assert not args.names
    names = args.names or list(REFS) + sorted(
        path.parent.parent.name[-4:] for path in EXPERIMENTS.glob("run_????/benchmark/metrics.json")
    )
    results = []
    learn = []
    keys = (
        [
            "matched_full_composite_fid",
            "matched_native_composite_psnr",
            "matched_native_composite_lpips",
            "matched_native_alpha_mae",
            "matched_native_edge_mae",
            "matched_native_fringe_mae",
            "matched_native_interior_mae",
            "matched_aim_transparent_alpha_mae",
            "snapshot_seconds",
        ]
        if args.matched
        else [
            "composite_fid",
            "native_composite_psnr",
            "native_composite_lpips",
            "native_alpha_mae",
            "native_edge_mae",
            "native_fringe_mae",
            "aim_transparent_alpha_mae",
            "axis_patch_fid",
            "axis_psnr",
            "opaque_alpha_mae",
            "decode_ms",
            "steps",
            "layers_fid",
            "layers_alpha_fid",
            "photo_fid",
        ]
    )
    print("name", *(key.removeprefix("matched_").removeprefix("native_") for key in keys))
    for name in names:
        assert name in REFS or re.fullmatch(r"[0-9]{4}", name)
        row, probes = describe(name)
        results.append(row)
        learn.extend(probes)
        print(name, *["-" if row.get(key) is None else f"{row[key]:.6g}" for key in keys])
    if args.save:
        DESTINATION.mkdir(exist_ok=True, parents=True)
        save("all-measurements", results)
        save("downstream", learn)
        save(
            "screening",
            [
                {key: row.get(key) for key in ["name", "channels", "parameters", *keys, "weights"]}
                for row in results
            ],
        )


if __name__ == "__main__":
    main()
