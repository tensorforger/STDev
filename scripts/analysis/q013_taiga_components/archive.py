"""Preserve compact numeric evidence and training checks for the Taiga component study."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import DATASETS, OUTPUT, PRIMARY, QUESTION, SOURCES

ARCHIVE = RESEARCH_DIRECTORY / "questions" / QUESTION / "results.json"
COMPONENTS = {
    "original": ("original", "original"),
    "translator": ("translator", "original"),
    "decoder": ("original", "decoder"),
    "joint": ("joint", "joint"),
    "translator_fast": ("translator_fast", "original"),
    "separate": ("translator", "decoder"),
    "joint_translator": ("joint", "original"),
    "joint_decoder": ("original", "joint"),
}


def crops(source: str, study: str) -> dict:
    """Compare all saved crops to the intact fitted pair under the same sampler and noise."""
    report = json.loads((OUTPUT / f"legacy_{source}_{study}.json").read_text())
    series = report.pop("series")
    if report["count"] != 128 or report["source"] != source or report["seed"] != 2981:
        raise ValueError((source, study))
    comparisons = {}
    for name, measurements in series.items():
        changes = {}
        for metric, values in measurements.items():
            left = np.asarray(values)
            right = np.asarray(series["fitted_fitted"][metric])
            if left.shape != (128,) or not np.isclose(left.mean(), report["summary"][name][metric]):
                raise ValueError((source, study, name, metric))
            delta = right - left
            changes[metric] = dict(
                difference=float(delta.mean()),
                se=float(delta.std(ddof=1) / np.sqrt(len(delta))),
                improved=int(np.count_nonzero(delta > 0 if metric == "psnr" else delta < 0)),
            )
        comparisons[name] = changes
    return dict(**report, to_matched=comparisons)


def validate(report: dict, source: str, dataset: str) -> None:
    """Require the exact component pairing and verify the readable metric relationships."""
    settings = report["settings"]
    if settings["dataset"] != DATASETS[dataset] or settings["source"] != source:
        raise ValueError(settings)
    if (
        settings["seed"],
        settings["noise"],
        settings["hff"],
        settings["precision"],
        settings["count"],
        settings["weights"],
        settings["sampler"],
    ) != (917, 1.0, None, "bfloat16", 1000, "raw", "4 calls, shift 1.25, correction 0.55"):
        raise ValueError(settings)
    scores = report["scores"]
    if not set(PRIMARY).issubset(scores) or dataset == "axis" and set(scores) != set(COMPONENTS):
        raise ValueError(scores.keys())
    for pair, row in scores.items():
        if (row["translator"], row["decoder"]) != COMPONENTS[pair]:
            raise ValueError(pair)
    patch = {key: row["patch_fid"] for key, row in scores.items()}
    joint = patch["original"] - patch["joint"]
    translator = patch["original"] - patch["translator"]
    decoder = patch["original"] - patch["decoder"]
    if not np.isclose(report["extra_patch_fid_gain"]["difference"], joint - translator - decoder):
        raise ValueError((source, dataset))


def collect(finding: str) -> dict:
    """Link replay summaries to crop diagnostics and immutable training fingerprints."""
    measurements = {}
    training = {}
    legacy = {}
    for dataset in DATASETS:
        measurements[dataset] = {}
        for source in SOURCES:
            report = json.loads((OUTPUT / f"{source}_{dataset}.json").read_text())
            validate(report, source, dataset)
            job = report.pop("training")
            if training.setdefault(source, job) != job:
                raise ValueError("Each dataset must use the same weights and schedule")
            measurements[dataset][source] = report
    for field in (
        "order",
        "steps",
        "samples",
        "pixels",
        "samples_per_source",
        "updates_per_geometry",
        "schedule",
    ):
        if training["h3"][field] != training["flux"][field]:
            raise ValueError(field)
    for source in SOURCES:
        legacy[source] = {
            key: crops(source, key)
            for key in ("early", "selected", "cross_matched", "cross_selected")
        }
        base = legacy[source]["early"]["fingerprints"]
        matched = legacy[source]["cross_matched"]["fingerprints"]
        selected = legacy[source]["selected"]
        alternate = legacy[source]["cross_selected"]
        for part in ("decoder", "translator"):
            if base["original"][part] != training[source]["initial"][part]:
                raise ValueError((source, part))
            if matched["fitted"][part] != training[source]["arms"]["joint"]["final"][part]:
                raise ValueError((source, part))
        if base["original"]["decoder"] != base["velocity"]["decoder"]:
            raise ValueError(source)
        for key in ("fitted_original", "fitted_fitted"):
            for metric, score in selected["summary"][key].items():
                if not np.isclose(score, alternate["summary"][key][metric], atol=1e-5):
                    raise ValueError((source, key, metric))
    for source, other in (("h3", "flux"), ("flux", "h3")):
        for study in ("cross_selected", "cross_matched"):
            donor = legacy[other][study]["fingerprints"]["fitted"]["decoder"]
            if legacy[source][study]["fingerprints"]["other"]["decoder"] != donor:
                raise ValueError((source, study))
    return dict(finding=finding, training=training, measurements=measurements, crops=legacy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finding")
    options = parser.parse_args()
    finding = options.finding or json.loads(ARCHIVE.read_text())["finding"]
    result = collect(finding)
    ARCHIVE.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
