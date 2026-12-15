"""Cross-check every final AR11 training clock, benchmark row, and model artifact."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from cost import Stage, cost
from recipes import BASELINE, compare
from summary import all_sources, collect


def digest(path: Path) -> str:
    """Compute a streaming SHA-256 without deserializing weights."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Validate all 60 timed trials and write a local manifest with recipe costs."""
    if not __debug__:
        raise RuntimeError("Run verify.py without -O to enable assertions")
    name = "ar11_ayvae"
    folder = RESEARCH_OUTPUTS_DIRECTORY / name
    source = RESEARCH_DIRECTORY / name
    analysis = ANALYSIS_OUTPUTS_DIRECTORY / name
    analysis.mkdir(parents=True, exist_ok=True)
    runs = [f"run_{i:04d}" for i in range(60)]
    assert sorted(p.stem for p in (source / "runs").glob("run_*.py")) == runs
    paths = [folder / run / "benchmark/metrics.json" for run in runs]
    benchmark_paths = all_sources(paths)
    records = collect(benchmark_paths)
    assert len(benchmark_paths) == 66
    for path in benchmark_paths:
        settings = json.loads(path.read_text())["settings"]
        assert settings["weights"] == "model" and settings["seed"] == 0
        assert settings["decoder"] == "ay_rgb_teacher"
    clock = 0.0
    count = 0
    hashes = {}
    for run, path in zip(runs, paths, strict=True):
        report = json.loads(path.read_text())
        info = json.loads((folder / run / "train.json").read_text())
        assert report["settings"]["run"] == run
        elapsed = info["history"][-1]["seconds"]
        assert 1800 <= elapsed, (run, elapsed)
        assert all(math.isfinite(x["loss"]) for x in info["history"])
        assert all(
            a["seconds"] < b["seconds"] and a["step"] < b["step"]
            for a, b in zip(info["history"], info["history"][1:])
        )
        stage = Stage(run[-4:])
        assert cost([stage])["training_gpu_minutes"] >= 30
        file = folder / run / "checkpoints/model.safetensors"
        with safe_open(file, framework="numpy") as state:
            parameters = 0
            for key in state.keys():
                values = state.get_tensor(key)
                assert np.isfinite(values).all(), (run, key)
                if not key.endswith(".alignment_shift"):
                    parameters += values.size
            assert parameters == info["parameters"], (run, parameters, info["parameters"])
        hashes[run] = dict(
            weights=digest(file),
            benchmark=digest(path),
            other_sources={
                extra.parent.name: digest(extra)
                for extra in sorted(path.parent.glob("source_*/metrics.json"))
            },
            training=digest(folder / run / "train.json"),
            code=digest(source / "runs" / f"{run}.py"),
            parameters=parameters,
            seconds=elapsed,
        )
        clock += elapsed
        count += len(report["rows"])
    for row in records:
        assert all(
            math.isfinite(row[key]) and row[key] > 0
            for key in ["patch_fid", "psnr", "fid", "color"]
        ), row["name"]
        if row["name"] in runs:
            assert row["active"] > 0 and row["sample_ms"] > 0 and row["forward_ms"] > 0
            assert math.isfinite(row["latent_mse"])
    references = [row for row in records if row["name"] not in runs]
    assert {row["name"] for row in references} == {"oracle", "pixel_bicubic", "qwen", "flux"}
    assert len(references) == 4
    assert count == 96 and len(records) == 106
    print(
        "trials",
        len(runs),
        "primary",
        count,
        "all model scores",
        len(records) - len(references),
        "references",
        len(references),
        "clock GPU hours",
        clock / 3600,
    )
    print("full checksums", len(hashes))
    recipes = compare(
        {
            "baseline": BASELINE,
            "pruned": ("0053:100", "0053:20", "0053:5", "0016/readout2", "0019/readout2"),
            "fast": ("0053:100", "0053:20", "0053:5", "0020/early_05", "0022/early_05"),
            "target": ("0053:100", "0053:20", "0053:5", "0016/target2", "0019/target2"),
            "mixed": ("0053:100", "0053:20", "0053:5", "0020/early_05", "0058"),
            "adjusted": (
                "0053:100",
                "0053:20",
                "0053:5",
                "0020/early_05",
                "0058/covariance_matched",
            ),
            "direct": ("0053:100", "0053:20", "0053:5", "0056", "0058"),
        }
    )
    for key, record in recipes.items():
        print(
            key,
            record["gpu_minutes_with_calibration"],
            record["ideal_minutes_including_calibration"],
            record["saved_percent"],
            record["teacher_evaluations_min"],
            record["teacher_evaluations_max"],
        )
    report = dict(
        phase=name,
        seconds=clock,
        runs=hashes,
        recipes=recipes,
        primary_rows=count,
        model_rows=len(records) - len(references),
        references=len(references),
        common={
            file: digest(source / file) for file in ("benchmark.py", "interface.py", "phase.sh")
        },
    )
    (analysis / "verified_runs.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
