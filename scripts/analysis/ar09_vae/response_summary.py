"""Report paired reconstruction, transfer and latent-edit effects in the continuation study."""

import argparse
import sys
from pathlib import Path

import numpy as np

from stdev.paths import RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from frozen_curve import ROOT as PRIOR
from frozen_curve import read
from response_controls import BASE, ROOT, START, TRIALS, directory, write_json

MODELS = (BASE, START, *TRIALS)
PAIRS = (
    (BASE, START),
    (START, "0144"),
    ("0144", "0145"),
    ("0145", "0146"),
    ("0145", "0147"),
    ("0146", "0147"),
    (START, "0145"),
    (START, "0146"),
    (START, "0147"),
)
FEATURES = ROOT.parent / "patch_effect"
TRANSFER = RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "steppe" / BASE / "benchmark"


def estimates(y: np.ndarray, x: np.ndarray) -> dict:
    """Summarize differences for corresponding photographs, with positive counts and paired SE."""
    assert y.ndim == 1 and y.shape == x.shape and len(y) > 1
    d = y - x
    return dict(
        mean=float(d.mean()),
        se=float(d.std(ddof=1) / len(d) ** 0.5),
        positive=int((d > 0).sum()),
        count=len(d),
    )


def omitted(a: dict, b: dict) -> dict:
    assert (
        a["indices"] == b["indices"]
        and a["reference"] == b["reference"]
        and a["minute"] == b["minute"]
    )
    d = np.array(b["removed"]) - a["removed"]
    assert len(d) == 20
    return dict(
        difference=b["full"] - a["full"],
        se=float(d.std() * np.sqrt(len(d) - 1)),
        minimum=float(d.min()),
        maximum=float(d.max()),
    )


def axis(mode: str) -> None:
    summary = {}
    scores = {}
    psnr = {}
    sample_names = [f"{i:04d}" for i in range(1000)]
    for name in MODELS:
        if mode == "roundtrip":
            place = directory(name) / "benchmark"
            target = f"{name}_0.json"
        else:
            place = (
                TRANSFER if name == BASE else (PRIOR if name == START else ROOT) / "steppe" / name
            )
            target = "0133_120.json" if name == BASE else f"0133_{name}_120.json"
        record = read(place / "metrics.json")
        raw = read(place / "per_image.json")
        assert raw["sample_names"] == sample_names
        psnr[name] = np.asarray(raw["psnr"])
        summary[name] = dict(record["quality"])
        if mode == "roundtrip":
            timings = read(FEATURES / f"{name}_timings.json")
            summary[name]["decode"] = record["speed"]["decode"]["latency_ms_mean"]
            summary[name]["timing_median"] = float(
                np.median([t["decode"]["latency_ms_mean"] for t in timings])
            )
        else:
            settings = record["settings"]
            assert (
                settings["decoder"] == name and settings["vae"] == BASE and settings["steps"] == 30
            )
            assert not settings["hff"] and settings["seed"] == 0 and settings["minute"] == 120
            if name in TRIALS:
                assert settings["conditioning_encoder"] == BASE
                assert (
                    settings["reference_predictions"]
                    == read(PRIOR / "steppe" / START / "metrics.json")["settings"]["predictions"]
                )
        print(
            name,
            mode,
            *(round(summary[name][k], 5) for k in ("patch_fid", "fid", "psnr")),
            round(summary[name].get("timing_median", 0), 3),
        )
        if (FEATURES / target).exists():
            scores[name] = read(FEATURES / target)
            assert abs(scores[name]["full"] - summary[name]["patch_fid"]) < 1e-5
    comparisons = {}
    for a, b in PAIRS:
        record = dict(psnr=estimates(psnr[b], psnr[a]))
        if a in scores and b in scores:
            record["patch_fid"] = omitted(scores[a], scores[b])
        comparisons[b + "_" + a] = record
        print(
            b,
            "minus",
            a,
            *(round(v, 5) for v in record.get("patch_fid", {}).values()),
            "PSNR",
            round(record["psnr"]["mean"], 4),
            round(record["psnr"]["se"], 4),
            record["psnr"]["positive"],
        )
    write_json(ROOT / f"{mode}_summary.json", dict(summary=summary, paired=comparisons))


def cross() -> None:
    summary = {}
    for name in TRIALS[1:]:
        native = directory(name) / "benchmark"
        record = {}
        for key in ("old_encoder", "old_decoder", "joint", "conditioned"):
            path = native if key == "joint" else ROOT / key / name
            values = read(path / "metrics.json")
            record[key] = values["quality"]
            compare_to = {
                "old_encoder": native,
                "old_decoder": directory(BASE) / "benchmark",
                "joint": directory("0144") / "benchmark",
                "conditioned": ROOT / "steppe" / name,
            }[key]
            y, x = (read(p / "per_image.json") for p in (path, compare_to))
            assert y["sample_names"] == x["sample_names"]
            record[key]["delta_psnr"] = estimates(np.asarray(y["psnr"]), np.asarray(x["psnr"]))
        first, second = (read(FEATURES / f"0133_{name}{suffix}_120.json") for suffix in ("", "_lr"))
        record["conditioned"]["delta_patch"] = omitted(first, second)
        print(
            name,
            [(k, round(v["patch_fid"], 4), round(v["psnr"], 4)) for k, v in record.items()],
            record["conditioned"]["delta_patch"],
        )
        summary[name] = record
    write_json(ROOT / "cross_summary.json", summary)


def paired_bootstrap(x: np.ndarray, y: np.ndarray, ids: np.ndarray) -> dict:
    """Compute an image-level interval on RMS error of the change in decoder response."""
    a, b = (np.sqrt(t[ids].mean(1)) for t in (x, y))
    difference = b - a
    return dict(
        estimate=float(np.sqrt(y.mean()) - np.sqrt(x.mean())),
        interval=np.quantile(difference, [0.025, 0.975]).tolist(),
    )


def edits() -> None:
    data = {name: read(ROOT / "edits" / f"{name}.json") for name in MODELS}
    assert len({item["source"] for item in data.values()}) == 1
    rng = np.random.default_rng(372026)
    ids = rng.integers(0, 128, size=(10000, 128))
    summary = {}
    for k in data[BASE]["values"]:
        cases = {}
        pairs = {}
        print(
            k, "RMS, edge %, boundary, response mismatch, projection, cosine, changed error, PSNR"
        )
        for name, row in data.items():
            case = row["results"][k]
            assert abs(case["normalized"] - data[BASE]["results"][k]["normalized"]) < 1e-7
            cases[name] = case
            print(
                name,
                *(
                    round(case[x], 4)
                    for x in (
                        "rms",
                        "edge_fraction",
                        "boundary",
                        "delta",
                        "projection",
                        "cosine",
                        "changed_error",
                        "psnr",
                    )
                ),
            )
        for a, b in PAIRS[1:]:
            left, right = (data[n]["values"][k] for n in (a, b))
            pairs[b + "_" + a] = {}
            for key, column in (
                ("change_mismatch", 2),
                ("base_mismatch", 3),
                ("edited_mismatch", 4),
            ):
                x, y = (np.asarray(row["errors"])[:, column] for row in (left, right))
                pairs[b + "_" + a][key] = paired_bootstrap(x, y, ids)
            pairs[b + "_" + a]["psnr"] = estimates(
                np.asarray(right["psnr"]), np.asarray(left["psnr"])
            )
        summary[k] = dict(cases=cases, pairs=pairs)
    write_json(ROOT / "edit_summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["roundtrip", "steppe", "edits", "cross", "all"])
    task = parser.parse_args().task
    for mode in ("roundtrip", "steppe"):
        if task in ("all", mode):
            axis(mode)
    if task in ("all", "edits"):
        edits()
    if task in ("all", "cross"):
        cross()
