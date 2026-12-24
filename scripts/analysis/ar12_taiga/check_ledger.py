"""Check the complete AR12 search separately from the six deployed packages."""

import argparse
import json
import math
from collections import Counter
from datetime import datetime
from typing import Any

from stdev.paths import RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
AXIS = "axis_v1_1k_taiga"
HOLDOUT = "taiga_holdout_4klsdb_1k"
FAMILIES = ("h3", "flux")


def read(name: str) -> Any:
    """Use the saved ledgers without looking at training or evaluation caches."""
    return json.loads((PHASE / f"{name}.json").read_bytes())


def check_pairs(rows: list[dict]) -> Counter:
    """Check image populations, device, identities and aggregate arithmetic for each contrast."""
    packages = {
        (item["source"], item["effort"]): item["sha256"]
        for item in read("artifacts")
        if item["kind"] == "decoder"
    }
    assert len(packages) == 6
    unique = set()
    counts = Counter()
    for row in rows:
        key = (row["dataset"], row["first"], row["second"])
        assert key not in unique and key[0] in (AXIS, HOLDOUT)
        unique.add(key)
        counts[key[0]] += 1
        a, b = row["baseline"], row["candidate"]
        assert a["name"] == key[1] and b["name"] == key[2]
        assert row["source"] == a["source"] == b["source"]
        assert key[0] == a["dataset"] == b["dataset"]
        assert row["images"] == a["count"] == b["count"] == 1000
        assert a["hff"] is None and b["hff"] is None
        assert a["gpu"] == b["gpu"] == "NVIDIA GeForce RTX 5090"
        assert a["seed"] == 917 and b["seed"] in (917, 6129, 9337)
        if key[0] == HOLDOUT:
            for method in (a, b):
                if method["name"] == row["source"] + "_stock_917":
                    assert method is a
                else:
                    assert method["sha256"] == packages[row["source"], method["effort"]]
        assert 0 <= row["psnr_improved_fraction"] <= 1
        for metric, uncertainty, tolerance in (
            ("patch_fid", "patch_fid_local_se", 0.002),
            ("psnr", "psnr_se", 1e-8),
        ):
            assert 0 <= row[uncertainty] < math.inf
            assert abs(b[metric] - a[metric] - row[metric + "_difference"]) < tolerance
    return counts


def check(final: bool) -> dict:
    """Match trial and replay clocks and count each trained model exactly once."""
    state = read("status")
    rows = read("results")
    training = read("training")
    effects = read("effects")
    begin, end = (datetime.fromisoformat(state[k]) for k in ("started", "deadline"))
    assert (end - begin).total_seconds() == 86400
    entries = {r["key"]: r for r in rows}
    assert len(entries) == len(rows)
    plans = sorted(path.stem for path in (PHASE / "runs").glob("run_????.py"))
    assert plans == [f"run_{i:04d}" for i in range(len(plans))]
    assert sorted(training) == plans[: len(training)]
    assert set(training) == {r["key"] for r in rows if not r["variant"] and not r["reference"]}
    if final:
        assert len(training) == len(plans)
        assert all(r[1] in ("Scored", "Verified", "Rejected") for r in state["experiments"])
        assert all(r[0] in ("open", "answered") for r in state["questions"])
        assert {"17f", "17g"} <= set(effects)
    for row in rows:
        assert row["source"] in FAMILIES and row["dataset"] == AXIS
        assert row["count"] == 1000 and row["seed"] == 917 and row["hff"] is None
        assert row["gpu"] == "NVIDIA GeForce RTX 5090"
        assert 0 < row["latency_ms"] <= row["p95_ms"] < math.inf
        assert all(0 < row[k] < math.inf for k in ("fid", "patch_fid", "psnr"))
        assert begin <= datetime.fromisoformat(row["finished"]) <= end
        if not row["reference"]:
            assert row["name"] in training
            assert row["source"] == entries[row["name"]]["source"]
            assert row["key"] == (row["name"] + "/" + row["variant"]).rstrip("/")
    sources = Counter()
    for key, job in training.items():
        index = int(key[4:])
        for parent in (job["parent"], job["initial"]):
            assert parent is None or 0 <= parent < index
        raw = entries[key]
        sources[raw["source"]] += 1
        assert raw["source"] == FAMILIES[index % 2]
        assert abs(raw["training_seconds"] - job["seconds"]) < 0.01
        assert 0 < job["samples"] == sum(job["sources"].values())
        assert set(job["sources"]) <= {"photos", "4klsdb", "relaion", "danbooru", "prism"}
        if job["geometries"]:
            assert raw["steps"] == sum(job["geometries"].values())
    for source, choices in state["selections"].items():
        for effort, key in choices.items():
            row = entries[key]
            assert row["source"] == source and row["effort"] == effort
            assert "optimized_graph" in key
    studies = [study for group in effects.values() for study in group]
    for study in studies:
        assert len(study["labels"]) == len(study["results"])
        assert set(study["weights"]) == set(study["results"])
        for weights in study["weights"].values():
            assert len(weights) == len(study["arms"]) and sum(weights) == 0
        for number in study["arms"]:
            assert number % 2 == 0 and number + 1 < len(training)
    matches = check_pairs(read("paired"))
    references = [r for r in rows if r["reference"]]
    return dict(
        trained=len(training),
        by_source=dict(sources),
        gpu_hours=sum(item["seconds"] for item in training.values()) / 3600,
        samples=sum(item["samples"] for item in training.values()),
        axis_rows=len(rows),
        references=sum(not r.get("graph") for r in references),
        reference_graphs=sum(bool(r.get("graph")) for r in references),
        replays=len(rows) - len(references) - len(training),
        paired_axis=matches[AXIS],
        paired_reserved=matches[HOLDOUT],
        studies=len(studies),
        contrasts=sum(len(item["labels"]) for item in studies),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-progress", action="store_true", help="Allow unfinished plans")
    print(json.dumps(check(not parser.parse_args().in_progress), indent=2))
