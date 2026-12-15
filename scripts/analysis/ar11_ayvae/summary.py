"""Collect completed canonical AR11 results, with explicit reference and stage costs."""

import argparse
import csv
import json
from pathlib import Path

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

PHASE = "ar11_ayvae"
SUITE = "axis_v1_1k_ayvae"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def all_sources(paths: list[Path]) -> list[Path]:
    """Include each trained task once, with its requested source and matching run."""
    outputs = []
    for path in paths:
        outputs.append(path)
        metadata = read(path.parents[1] / "train.json")
        counts = metadata.get("source_samples")
        if not counts:
            continue
        if sum(counts.values()) != metadata["samples"]:
            raise ValueError(f"Inconsistent source counts for {path}")
        settings = read(path)["settings"]
        if settings["source"] not in counts:
            raise ValueError(f"Unknown primary task in {path}")
        for source in counts:
            if source != settings["source"]:
                extra = path.parent / f"source_{source}" / path.name
                label = read(extra)["settings"]
                if label["source"] != source or label["weights"] != settings["weights"]:
                    raise ValueError(f"Unexpected source or checkpoint in {extra}")
                outputs.append(extra)
    return outputs


def collect(paths: list[Path]) -> list[dict]:
    references = BENCHMARK_OUTPUTS_DIRECTORY / SUITE
    scores = {}
    records = []
    for path in sorted(references.glob("reference_*/metrics.json")) + paths:
        result = read(path)
        settings = result["settings"]
        assert settings["dataset"] == SUITE and settings["images"] == 1000 and not settings["hff"]
        reference = settings["reference"]
        if reference:
            scores[reference] = result["rows"][0]["patch_fid"]
            metadata = {}
        else:
            folder = path.parents[2] if path.parent.name.startswith("source_") else path.parents[1]
            metadata = read(folder / "train.json")
            assert folder.name == settings["run"]
            assert metadata["history"][-1]["seconds"] >= 1800
        for row in result["rows"]:
            parent = {"low": "pixel_bicubic", "qwen": "qwen", "flux": "flux"}.get(
                settings.get("source")
            )
            fraction = None
            if parent:
                fraction = (scores[parent] - row["patch_fid"]) / (scores[parent] - scores["oracle"])
            last = metadata["history"][-1] if metadata else {}
            updates = last.get("step")
            source_samples = metadata.get("source_samples", {}).get(settings.get("source"))
            if source_samples is not None:
                updates, remainder = divmod(source_samples, metadata["batch"])
                if remainder or sum(metadata["source_samples"].values()) != metadata["samples"]:
                    raise ValueError(f"Inconsistent source batch counts for {path}")
            elif metadata.get("schedule") == "sequential":
                first = metadata["milestones"]["minute_05"]["step"]
                updates = first if row["effort"] == 100 else updates - first
            elif metadata.get("schedule") == "refinement" and row["effort"] == 100:
                updates = 0
            elif metadata.get("schedule") == "cycle":
                cycle = (20, 4, 20, 1)
                updates = sum(cycle[i % 4] == row["effort"] for i in range(updates))
            records.append(
                dict(
                    name=reference or settings["run"],
                    dataset=settings["dataset"],
                    images=settings["images"],
                    hff=settings["hff"],
                    source=settings.get("source"),
                    effort=row["effort"],
                    active=row.get("parameters"),
                    stored=metadata.get("parameters"),
                    sampler=settings.get("sampler"),
                    temperature=settings.get("temperature"),
                    steps=settings.get("steps"),
                    shift=settings.get("shift"),
                    seed=metadata.get("seed"),
                    inference_seed=settings.get("seed"),
                    checkpoint=settings["weights"],
                    patch_fid=row["patch_fid"],
                    fid=row["fid"],
                    psnr=row["psnr"],
                    color=row["chroma_ciede2000"],
                    low_mse=row["low_res_mse"],
                    reference=parent,
                    fraction=fraction,
                    latent_mse=row.get("raw_latent_mse"),
                    forward_ms=row.get("forward_ms", {}).get("mean"),
                    sample_ms=row.get("sample_ms", {}).get("mean"),
                    peak_model_mb=row.get("peak_model_mb"),
                    updates=updates,
                    run_updates=last.get("step"),
                    samples=updates * metadata["batch"] if metadata else None,
                    run_samples=metadata.get("samples"),
                    source_samples=source_samples,
                    seconds=last.get("seconds"),
                    warmup=metadata.get("warmup_seconds"),
                    evaluation=row["evaluation_seconds"],
                )
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--write", type=Path)
    parser.add_argument("--all-sources", action="store_true", help=all_sources.__doc__)
    arguments = parser.parse_args()
    base = RESEARCH_OUTPUTS_DIRECTORY / PHASE
    paths = [base / f"run_{name}" / "benchmark" / "metrics.json" for name in arguments.runs]
    paths = paths or sorted(base.glob("run_????/benchmark/metrics.json"))
    records = collect(all_sources(paths) if arguments.all_sources else paths)
    if arguments.write:
        arguments.write.parent.mkdir(parents=True, exist_ok=True)
        with arguments.write.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    task_columns = " Source | Source images |" if arguments.all_sources else ""
    print(
        f"| Run |{task_columns} Effort | M | Steps | Updates | Patch FID | FID | PSNR | ΔE | 1 pass ms | Sample ms |"
    )
    print("|---|" + "---:|" * (12 if arguments.all_sources else 10))
    for row in records:

        def number(key: str, scale: float = 1.0, digits: int = 2) -> str:
            return "—" if row[key] is None else f"{row[key] / scale:.{digits}f}"

        extra = ""
        if arguments.all_sources:
            key = "source_samples" if row["source_samples"] is not None else "samples"
            extra = f" {row['source'] or '—'} | {number(key, digits=0)} |"
        print(
            f"| {row['name']} |{extra} {number('effort', digits=0)} | {number('active', 1e6)} | "
            f"{number('steps', digits=0)} | {number('updates', digits=0)} | {number('patch_fid', digits=4)} | "
            f"{number('fid', digits=3)} | {number('psnr')} | {number('color', digits=3)} | "
            f"{number('forward_ms')} | {number('sample_ms')} |"
        )


if __name__ == "__main__":
    main()
