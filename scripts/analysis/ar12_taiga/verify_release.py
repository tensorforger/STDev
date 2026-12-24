"""Join the selection, exported bytes, paired scores, timings and tiled measurements by identity."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

from stdev.paths import EXPORTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.vaes.taiga import EFFORTS, SOURCES, decoder_name, read_metadata

sys.path.insert(0, str(Path(__file__).parent))
from paired import DATASETS

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
SEEDS = (917, 6129, 9337)


def read(name: str) -> dict | list:
    return json.loads((PHASE / f"{name}.json").read_bytes())


def unique(records: list[dict], **fields: object) -> dict:
    """Find one record, guarding against accidentally scoring a different export of the same run."""
    matches = [r for r in records if all(r.get(k) == v for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one match for {fields}, found {len(matches)}")
    return matches[0]


def metrics(score: dict, dataset: str, seed: int = 917) -> None:
    """Require the expected input convention and finite metrics in each 1,000-image result."""
    if (score["dataset"], score["count"], score["seed"], score["hff"]) != (
        dataset,
        1000,
        seed,
        None,
    ):
        raise ValueError(f"Unexpected benchmark protocol for {score['name']}")
    for field in ("patch_fid", "psnr", "fid", "latency_ms", "p95_ms"):
        if not math.isfinite(score[field]) or score[field] <= 0:
            raise ValueError((field, score[field]))


def optimized_suffix(context: bool, rgb: bool) -> str:
    """Suffix for the graph that was timed and scored for this checkpoint."""
    if rgb and not context:
        raise ValueError("A single-pass RGB preview requires fused context")
    return ("_context" if context else "") + ("_rgb" if rgb else "") + "_optimized_graph"


def package_replay(
    checks: list[dict],
    record: dict,
    dataset: str,
    fused_context: bool,
    fused_rgb: bool = False,
    seed: int = 917,
) -> dict:
    """Select the confirmation made with this exact file against the matching stock encoder."""
    item = unique(
        [
            r
            for r in checks
            if r["candidate"].get("sha256") == record["sha256"]
            and r["candidate"]["seed"] == seed
            and r["candidate"].get("optimized")
            and r["candidate"].get("fused_context", False) == fused_context
            and r["candidate"].get("fused_rgb", False) == fused_rgb
        ],
        first=record["source"] + "_stock_917",
        dataset=dataset,
    )
    result = item["candidate"]
    metrics(result, dataset, seed)
    metrics(item["baseline"], dataset)
    if (
        any(result[k] != record[k] for k in ("run", "source", "effort"))
        or result["weights"] != record["filename"]
    ):
        raise ValueError("The measured package differs from the selected model")
    if item["images"] != 1000 or not result["graph"]:
        raise ValueError("Expected a full graph replay with paired errors")
    difference = result["patch_fid"] - item["baseline"]["patch_fid"]
    if abs(difference - item["patch_fid_difference"]) > 0.002:
        raise ValueError((difference, item["patch_fid_difference"]))
    if not math.isclose(
        result["psnr"] - item["baseline"]["psnr"], item["psnr_difference"], abs_tol=1e-4
    ):
        raise ValueError("Paired PSNR does not match the individual images")
    if not 0 <= item["patch_fid_local_se"] < math.inf or not 0 <= item["psnr_se"] < math.inf:
        raise ValueError("Invalid paired standard error")
    if [r["count"] for r in item["strata"]] != [1000, 200, 200, 200, 200, 200]:
        raise ValueError("Expected the full set and five equal texture groups")
    if seed != 917:
        return item
    for metric in ("alex_lpips", "color_shift_32"):
        rows = [group["fidelity"][metric] for group in item["strata"]]
        if len(rows) != 6 or not math.isclose(rows[0]["candidate"], result[metric], abs_tol=1e-7):
            raise ValueError((metric, result["name"]))
        for field in ("baseline", "candidate", "delta", "improved"):
            if not math.isclose(
                sum(row[field] for row in rows[1:]) / 5, rows[0][field], abs_tol=1e-7
            ):
                raise ValueError((field, metric))
        for row in rows:
            if (
                not 0 <= row["improved"] <= 1
                or not 0 <= row["se"] < math.inf
                or not math.isclose(row["candidate"] - row["baseline"], row["delta"], abs_tol=1e-7)
            ):
                raise ValueError((metric, row))
    return item


def replays(checks: list[dict], record: dict, dataset: str, original: dict) -> list[dict]:
    """Verify every deployed graph draw and its corresponding stock reconstruction."""
    seeds = SEEDS if original.get("noise") else SEEDS[:1]
    results = []
    for seed in seeds:
        item = package_replay(
            checks,
            record,
            dataset,
            original.get("fused_context", False),
            original.get("fused_rgb", False),
            seed,
        )
        candidate = item["candidate"]
        for key in ("parameters", "noise", "sampler"):
            if candidate.get(key) != original.get(key):
                raise ValueError((record["run"], seed, key))
        if candidate.get("fresh_rgb", False) != original.get("fresh_rgb", False):
            raise ValueError("RGB allocation strategy changed between sweep and export")
        if results and item["baseline"] != results[0]["baseline"]:
            raise ValueError("Comparison changed the native reference between seeds")
        results.append(item)
    return results


def compare_scores(original: dict, replay: dict) -> None:
    """Check that the independent package replay reproduces the selected sweep measurement."""
    metrics(original, DATASETS["axis"])
    for key in ("source", "sampler", "noise", "parameters"):
        if original.get(key) != replay.get(key):
            raise ValueError((key, original.get(key), replay.get(key)))
    for key in ("patch_fid", "fid", "psnr"):
        if abs(original[key] - replay[key]) > 1e-4:
            raise ValueError((original["name"], key, original[key], replay[key]))


def timing(
    series: dict, record: dict, fused_context: bool, fused_rgb: bool = False
) -> tuple[float, float]:
    """Return the optimized median and its speedup over a captured native decoder on the same GPU."""
    suffix = optimized_suffix(fused_context, fused_rgb)
    name = record["run"] + "_" + record["effort"] + suffix
    native = record["source"] + "_stock_graph"
    for order in series["orders"]:
        if sorted(order) != sorted(series["results"]):
            raise ValueError("Every block must time every decoder once")
    observed = series["results"][name]
    if (
        observed.get("fused_context", False) != fused_context
        or observed.get("fused_rgb", False) != fused_rgb
    ):
        raise ValueError("Timing used a different descriptor implementation")
    if observed["sha256"] != record["sha256"] or observed["name"] != record["filename"]:
        raise ValueError("Timing results from different weights")
    if series["dataset"] != DATASETS["axis"] or series["seed"] != 917 or series["hff"] is not None:
        raise ValueError("Timing dataset or sampling settings changed")
    calls = 31 * len(series["orders"])
    if calls < 62 or any(row["calls"] != calls for row in series["results"].values()):
        raise ValueError("Expected at least two complete shuffled blocks")
    return observed["median_ms"], series["results"][native]["median_ms"] / observed["median_ms"]


def tiles(tiling: list[dict], record: dict) -> tuple[dict, dict]:
    """Check the 16 real photos and both orientations of the synthetic 8K stress test."""
    matches = [
        test
        for test in tiling
        if test.get("sha256") == record["sha256"]
        and test.get("mask_partial", False) == (record["effort"] != "low")
        and test.get("optimized")
        and test.get("pin_tokens", False) == test.get("offload_tokens", False)
        and test.get("token_group", 4) == (2 if test.get("offload_tokens") else 4)
    ]
    photos = unique(matches, count=16, device="cpu")
    landscape = unique(matches, height=4320, width=7680, core=512)
    portrait = unique(matches, height=7680, width=4320, core=512)
    for core in ("0", "512", "1024"):
        row = photos["summary"][core]
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError((record["filename"], core))
    if photos["first_seed"] != 917 or photos["precision"] != "bfloat16":
        raise ValueError("Missing large-image checks")
    for item in (photos, landscape, portrait):
        if item["run"] != record["run"] or item["source"] != record["source"]:
            raise ValueError("Large images use another run")
    for item in (landscape, portrait):
        if (
            item["package"] != record["filename"]
            or item["repeats"] < 3
            or item["offload_tokens"] != photos["offload_tokens"]
            or item.get("pin_tokens", False) != photos.get("pin_tokens", False)
            or item.get("token_group", 4) != photos.get("token_group", 4)
            or item["device"] != photos["gpu"]
            or not all(
                math.isfinite(item[field]) and item[field] > 0
                for field in ("median_ms", "peak_mib", "workspace_mib")
            )
        ):
            raise ValueError(f"Invalid 8K test for {record['filename']}")
    return photos["summary"]["512"], max((landscape, portrait), key=lambda item: item["peak_mib"])


def host_test(studies: dict, record: dict, original: dict, device: str) -> dict:
    """Match a warmed CPU-state study with the selected decoder and verify both geometries."""
    flow = original.get("noise") is not None
    key = "state_" + record["run"] + ("_wide_masked" if flow else "_wide_final")
    case = studies.get(key, {})
    if case.get("mask_partial", False) != flow:
        raise ValueError(f"Inconsistent partial-window handling for {key}")
    expected = dict(
        sha256=record["sha256"],
        run=record["run"],
        source=record["source"],
        gpu=device,
        seed=917,
        core=512,
        warmups=1,
        repeats=2,
        pin=flow,
        offload_tokens=flow,
        group=2 if flow else 4,
    )
    for field, value in expected.items():
        if case.get(field) != value:
            raise ValueError((key, field, value))
    for size, height, width in (("4k", 2160, 3840), ("8k", 4320, 7680)):
        item = case[size]
        calls = case[size + "_calls"]
        if len(calls) != expected["repeats"] or (item["height"], item["width"]) != (height, width):
            raise ValueError(f"Wrong CPU-state trial geometry or repeat count for {key} {size}")
        if not all(math.isfinite(value) for value in item.values()):
            raise ValueError(f"Non-finite CPU-state trial {key} {size}")
        for metric in ("allocated_mib", "workspace_mib", "latency_ms"):
            aggregate = statistics.median if metric == "latency_ms" else max
            values = [trial[metric] for trial in calls]
            if not all(math.isfinite(v) and v > 0 for v in values) or item[metric] != aggregate(
                values
            ):
                raise ValueError((key, size, metric, values))
    if not 0 <= case["4k"]["mae"] < 1 or abs(case["4k"]["psnr"] - case["full"]["psnr"]) >= 0.1:
        raise ValueError(f"4K CPU-state comparison failed for {key}")
    return case


def local_file(record: dict, research: dict, original: dict) -> None:
    """Verify the byte identity, step number and parent hash of a local deployment package."""
    path = EXPORTS_DIRECTORY / record["filename"]
    with path.open("rb") as file:
        if (
            path.stat().st_size != record["bytes"]
            or hashlib.file_digest(file, "sha256").hexdigest() != record["sha256"]
        ):
            raise ValueError(path)
    info = read_metadata(path)
    if any(info[k] != record[k] for k in ("source", "effort", "run", "steps")):
        raise ValueError(path)
    if info["checkpoint_sha256"] != research["sha256"] or info["steps"] != original["steps"]:
        raise ValueError("Mismatched checkpoint")
    if info["checkpoint"] + ".safetensors" != research["filename"]:
        raise ValueError("Mismatched checkpoint name")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", action="store_true", help="Check the six local deployment files too"
    )
    args = parser.parse_args()
    choices = read("status")["selections"]
    artifacts = read("artifacts")
    rows = read("results")
    pairs = read("paired")
    times = read("timing")
    tiling = list(read("tiling").values())
    studies = read("host_state")
    print(
        "| Encoder | Effort | Run | Axis | Held-out | Median ms | Speedup | 4K peak MiB | 8K peak MiB |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for source in SOURCES:
        for effort in EFFORTS:
            key = choices[source][effort]
            original = unique(rows, key=key, source=source)
            fields = dict(
                source=source, effort=effort, run=original["name"], steps=original["steps"]
            )
            decoder = unique(
                artifacts, kind="decoder", filename=decoder_name(source, effort), **fields
            )
            research = unique(artifacts, kind="research", **fields)
            if args.local:
                local_file(decoder, research, original)
            context = original.get("fused_context", False)
            rgb = original.get("fused_rgb", False)
            axis = replays(pairs, decoder, DATASETS["axis"], original)[0]
            held = replays(pairs, decoder, DATASETS["holdout"], original)[0]
            compare_scores(original, axis["candidate"])
            compare_scores(unique(rows, key=source + "_stock"), axis["baseline"])
            median, speedup = timing(times[source + "_final"], decoder, context, rgb)
            label = original["name"] + "_" + effort + optimized_suffix(context, rgb)
            timed = times[source + "_final"]["results"][label]
            if timed.get("fresh_rgb", False) != original.get("fresh_rgb", False):
                raise ValueError("RGB allocation strategy changed in the repeated timing")
            photo, mosaic = tiles(tiling, decoder)
            host_test(studies, decoder, original, mosaic["device"])
            print(
                f"| {source} | {effort} | {original['name']} | {axis['candidate']['patch_fid']:.4f} | {held['candidate']['patch_fid']:.4f} | {median:.3f} | {speedup:.2f}× | {photo['allocated_mib']:.1f} | {mosaic['peak_mib']:.1f} |"
            )


if __name__ == "__main__":
    main()
