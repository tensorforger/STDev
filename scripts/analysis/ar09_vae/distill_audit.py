"""Audit 0133 decoder teaching data, the projection basis and synchronized training records."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from stdev.paths import TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import ROOT
from response_controls import digest, directory, read, write_json

CACHE = TRAINING_DATA_DIRECTORY / "ar09_distill_0133"


def audit() -> None:
    metadata = read(CACHE / "manifest.json")
    identity = metadata["source"]
    assert identity["rows"] == 2048 and identity["steps"] == 30 and identity["seed"] != 0
    assert digest(CACHE / "projection.pt") == metadata["projection"]
    basis = torch.load(CACHE / "projection.pt", map_location="cpu", weights_only=True)
    assert basis["source"] == identity
    original = TRAINING_DATA_DIRECTORY / "ar09_steppe_20k" / "0133"
    means = np.load(original / "1024.npy", mmap_mode="r")
    spread = np.array(read(original / "statistics.json")["std"], dtype=np.float32)
    assert len(set(identity["indices"])) == 2048
    assert set(identity["indices"]).isdisjoint(
        np.linspace(8192, 49690, 24).round().astype(int).tolist()
    )
    assert max(identity["indices"]) < 20000

    def inspect(entry: dict) -> dict:
        folder = CACHE / f"{entry['index']:03d}"
        assert len(entry["files"]) == 10 and all(
            digest(folder / f) == v for f, v in entry["files"].items()
        )
        shape = (32, 128, 128, 32)
        clean, generated = [
            np.load(folder / f"{key}_codes.npy", mmap_mode="r") for key in identity["modes"]
        ]
        assert clean.shape == generated.shape == shape
        first = entry["index"] * 32
        assert np.array_equal(
            clean, means[identity["indices"][first : first + 32]].transpose(0, 2, 3, 1)
        )
        changes = (generated.astype(np.float32) - clean) / spread
        delta = np.sqrt(np.square(changes).mean((1, 2, 3), dtype=np.float64))
        np.testing.assert_allclose(delta, entry["error"], rtol=2e-6)
        diagnostics = []
        for mode in identity["modes"]:
            assert np.load(folder / f"{mode}_rgb.npy", mmap_mode="r").shape == (32, 1024, 1024, 3)
            for i, width in enumerate(identity["channels"]):
                scores = np.load(folder / f"{mode}_features{i}.npy", mmap_mode="r")
                assert scores.shape == (32, 128 << i, 128 << i, width) and scores.dtype == np.int8
                sample = scores[:, ::17, ::17].astype(np.float32)
                diagnostics.append(
                    [float(sample.std() / 24), float((np.abs(sample) == 127).mean())]
                )
        return dict(error=delta.tolist(), stats=diagnostics)

    with ThreadPoolExecutor(max_workers=8) as pool:
        reports = list(pool.map(inspect, metadata["shards"]))
    errors = np.array([r["error"] for r in reports])
    diagnostics = np.array([r["stats"] for r in reports]).mean(0)
    assert errors.size == 2048 and np.isfinite(errors).all()
    assert diagnostics[:, 0].min() > 0.6 and diagnostics[:, 1].max() < 0.04
    result = dict(
        cache_sha=digest(CACHE / "manifest.json"),
        projection=metadata["projection"],
        explained=[r["explained"] for r in basis["projection"]],
        measurements=diagnostics.tolist(),
        rms=errors.mean(),
        sd=errors.std(),
        files=10 * len(reports),
    )
    write_json(ROOT / "cache" / "summary.json", result)
    write_json(ROOT / "cache" / "manifest.json", metadata)
    print(result, flush=True)


def controls(first: int) -> None:
    reports = [read(directory(f"{i:04d}") / "train.json") for i in range(first, first + 4)]
    for record in reports:
        assert record["initial_encoder"] == record["final_encoder"] == reports[0]["initial_encoder"]
        assert record["initial_decoder"] != record["final_decoder"]
        assert record["samples"] == 16 * record["steps"]
        assert 1800 <= record["seconds"] < 1808
        assert record["snapshots"][0]["seconds"] >= 900
    if reports[0]["synchronized"]:
        for key in ("seconds", "steps", "snapshots"):
            assert all(r["synchronized"] and r[key] == reports[0][key] for r in reports)
    if first == 148:
        assert len({r["initial_decoder"] for r in reports}) == 1
        assert len({str(r["first_batch"][:2]) for r in reports}) == 1
        assert (
            reports[0]["first_batch"]
            != reports[1]["first_batch"]
            == reports[2]["first_batch"]
            == reports[3]["first_batch"]
        )
    if first == 168:
        assert 160 <= reports[0]["comparison"] <= 163 and reports[1]["comparison"] == 157
        assert reports[2]["comparison"] == 159 and reports[3]["comparison"] == 157
        for number in ("0169", "0171"):
            for count in (2048, 4096, 11512):
                checkpoint = directory(number) / "checkpoints" / f"update_{count}.json"
                estimate = read(checkpoint)
                assert estimate["steps"] == count and checkpoint.with_suffix(".pt").exists()
                assert count > 4096 or estimate["constant_lr"]
                assert 0.0 < estimate["lr"] < 0.000301
        for record in reports:
            reference = read(directory(f"{record['comparison']:04d}") / "train.json")
            for key in (
                "seed",
                "gram",
                "pairs",
                "lr",
                "feature",
                "generated",
                "detail",
                "first_batch",
                "parent",
                "scratch",
                "initial_encoder",
                "teacher_crops",
                "checks",
            ):
                assert record.get(key) == reference.get(key), key
            assert not record["synchronized"]
            if "final_feature_weight" in record:
                assert record["final_feature_weight"] == 0 and record["final"]["head_norm"] == 0
    if first == 164:
        initial = read(directory("0141") / "train.json")
        assert all(
            r["synchronized"]
            and r["parent"] == "0133"
            and r["lr"] == 3e-4
            and r["seed"] == 0
            and r["gram"] == 0.6
            for r in reports
        )
        assert all(r["initial_decoder"] == initial["decoder_initial"] for r in reports)
        assert all(
            r["scratch"] and not r["generated"] and r["final_feature_weight"] == 0 for r in reports
        )
        assert reports[0]["first_rgb"] == initial["first_batch"][0]
        assert [r["teacher_crops"] for r in reports] == [0, 16, 8, 8]
        assert [r["feature"] for r in reports] == [0.0, 0.0, 0.0, 0.04]
        assert reports[-1]["final"]["head_norm"] == 0.0
        assert all(set(r["checks"]) == {"0", "32", "2048", "8192"} for r in reports)
        for step in reports[0]["checks"]:
            real, teacher, mixed, hint = (r["checks"][step] for r in reports)
            assert mixed == hint == [real[0], teacher[1]]
            assert real[0][1] == teacher[0][1] and real[1][1] == teacher[1][1]
            assert real[0][0] != teacher[0][0] and real[1][0] != teacher[1][0]
    if first == 160:
        initial = read(directory("0148") / "train.json")
        assert all(
            r["synchronized"] and r["parent"] == "0148" and r["lr"] == 8e-5 and r["seed"] == 160041
            for r in reports
        )
        assert all(not r["scratch"] and not r["generated"] for r in reports)
        assert len({str(r["first_batch"]) for r in reports}) == 1
        assert [r["gram"] for r in reports] == [1.2, 4.8, 1.2, 4.8]
        assert (
            reports[0]["initial_decoder"]
            == reports[1]["initial_decoder"]
            == initial["final_decoder"]
        )
        assert (
            reports[2]["initial_decoder"]
            == reports[3]["initial_decoder"]
            != initial["final_decoder"]
        )
    if first in (152, 156):
        baseline = read(directory("0148") / "train.json")
        for i, record in enumerate(reports, first):
            assert record["initial_encoder"] == baseline["final_encoder"]
            assert record["scratch"] and not record["generated"] and not record["synchronized"]
            assert record["parent"] == "0133" and record["lr"] == 3e-4
            for key in ("seed", "gram", "pairs", "feature", "detail", "first_batch"):
                assert record[key] == baseline[key], (i, key)
            elapsed = 0.0
            for step in (2048, 4096):
                path = directory(f"{i:04d}") / "checkpoints" / f"update_{step}.json"
                data = read(path)
                assert data["steps"] == step and data["constant_lr"]
                assert elapsed < data["seconds"] <= 0.55 * 1800 and path.with_suffix(".pt").exists()
                elapsed = data["seconds"]
    for i, record in enumerate(reports, first):
        print(
            i,
            record["seconds"],
            record["steps"],
            record["parameters"],
            record["peak_gb"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=int)
    args = parser.parse_args()
    if args.training:
        controls(args.training)
    else:
        audit()
