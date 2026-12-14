"""Cross-check benchmark, TensorBoard, sampler, resume and remote checkpoint records."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY
from stdev.pipelines.vae.checkpoint import Progress, read
from stdev.pipelines.vae.model import digest, verify_file
from stdev.pipelines.vae.selection import write_json
from stdev.storage.checkpoints import CHECKPOINT_BUCKET, download_checkpoint, latest_checkpoint
from stdev.storage.client import get_s3_client
from stdev.training.run_paths import RunPaths, training_run_paths


def check_state(paths: RunPaths) -> tuple[Progress, dict]:
    progress, payload = read(paths)
    if not payload or progress.step != payload["step"]:
        raise ValueError("Missing or stale checkpoint")
    optimizer = payload["optimizer"]["state"]
    if {int(values["step"]) for values in optimizer.values()} != {progress.step}:
        raise ValueError("Inconsistent Adam step")
    rng = payload["rng"]
    if len(set(state.contiguous().numpy().tobytes() for state in rng)) != len(rng):
        raise ValueError("Repeated RNG states across ranks")
    if payload["model"].keys() != payload["ema"].keys():
        raise ValueError("Mismatched raw and EMA tensors")
    for group in ("model", "ema"):
        for name, value in payload[group].items():
            if not torch.isfinite(value).all():
                raise ValueError(f"{group} has nonfinite {name}")
    return progress, dict(
        ranks=len(rng),
        optimizer_parameters=len(optimizer),
        tensors=len(payload["model"]),
        config=payload["model_config"],
    )


def events(paths: RunPaths, progress: Progress) -> tuple[list[dict], dict]:
    reader = EventAccumulator(str(paths.tensorboard), size_guidance={"scalars": 0}).Reload()
    tags = reader.Tags()["scalars"]
    scalars = {
        tag: {
            event.step: event.value for event in reader.Scalars(tag) if event.step <= progress.step
        }
        for tag in tags
    }
    for name, value in progress.samples.items():
        total = sum(scalars[f"train/data/{name}"].values())
        if int(total) != value:
            raise ValueError(
                f"Different {name} counts in checkpoint ({value}) and TensorBoard ({total})"
            )
    rows = []
    for path in sorted((paths.root / "evaluations").glob("step_*/metrics.json")):
        record = json.loads(path.read_text())
        step, label = record["settings"]["step"], record["settings"]["weights"]
        if step > progress.step:
            continue
        for key, value in record["quality"].items():
            observed = scalars[f"benchmark/{label}/{key}"][step]
            if not math.isclose(value, observed, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(f"{path} differs from TensorBoard for {key}")
        rows.append(
            dict(
                run=paths.root.name,
                step=step,
                weights=label,
                elapsed_seconds=round(scalars["train/elapsed"][step], 3),
                active_seconds=round(scalars["train/trained"][step], 3),
                lr=scalars["train/lr"][step],
                evaluation_seconds=record["seconds"],
                **record["quality"],
            )
        )
    expected = set(range(1, progress.next_evaluation // 600))
    slots = {int(row["elapsed_seconds"] // 600) for row in rows if row["weights"] == "raw"}
    if not expected.issubset(slots):
        raise ValueError(f"Missing ten-minute checks {sorted(expected - slots)}")
    if progress.finished and {row["weights"] for row in rows if row["step"] == progress.step} != {
        "raw",
        "ema",
    }:
        raise ValueError("Missing final raw or EMA")
    references = {tag: values[0] for tag, values in scalars.items() if tag.startswith("reference/")}
    return rows, references


def remote(paths: RunPaths, progress: Progress, rows: list[dict], restore: bool) -> list[dict]:
    records = [json.loads(line) for line in (paths.root / "uploads.jsonl").read_text().splitlines()]
    client = get_s3_client()
    history = paths.root / "restores.json"
    restored = json.loads(history.read_text()) if history.exists() else {}
    for entry in records:
        if entry["key"] in restored and restored[entry["key"]]["etag"] == entry["etag"]:
            entry["download_sha256"] = restored[entry["key"]]["sha256"]
    for entry in records[-24:]:
        item = client.head_object(Bucket=CHECKPOINT_BUCKET, Key=entry["key"])
        if item["ContentLength"] != entry["size"] or item["ETag"] != entry["etag"]:
            raise ValueError(f"Remote object changed {entry['key']}")
    keys = {entry["key"] for entry in records}
    for timestamp in range(3600, progress.next_upload, 3600):
        step = min(
            row["step"]
            for row in rows
            if row["weights"] == "raw" and row["elapsed_seconds"] >= timestamp
        )
        key = f"{paths.root.name}/checkpoint_{step:09d}.pt"
        if key not in keys:
            raise ValueError(f"Missing the upload for hour {timestamp // 3600}: {key}")
    if (
        progress.finished
        and Path(records[-1]["key"]).name != latest_checkpoint(paths.checkpoints).name
    ):
        raise ValueError("Latest R2 checkpoint is not the final step")
    if restore:
        name = Path(records[-1]["key"]).name
        expected = digest(paths.checkpoints / name)
        with TemporaryDirectory(prefix="restore_check_", dir=paths.cache) as directory:
            checkpoint = download_checkpoint(paths.root.name, name, Path(directory) / name)
            verify_file(checkpoint, expected)
            payload = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
            if (
                payload["step"] != payload["progress"]["step"]
                or name != f"checkpoint_{payload['step']:09d}.pt"
            ):
                raise ValueError(f"Wrong restored step for {name}")
            print("Downloaded", name, "step", payload["step"], "SHA-256", expected, flush=True)
            records[-1]["download_sha256"] = expected
            restored[records[-1]["key"]] = dict(sha256=expected, etag=records[-1]["etag"])
            write_json(history, restored)
    return records


def image_changes(paths: RunPaths, stage: str) -> dict:
    """Compare the selected posterior means with 0133 in the same 1,000-photo order."""
    manifest = paths.root / "selected.json"
    if not manifest.exists():
        return {}
    record = json.loads(manifest.read_text())
    directory = paths.root / "evaluations" / f"step_{record['step']:09d}_{record['weights']}"
    if stage != "rgb":
        directory = directory / "axis"
    reference = BENCHMARK_OUTPUTS_DIRECTORY / "vae_roundtrip_axis_v1_1k" / "production_v1_0133"
    baseline = json.loads((reference / "per_image.json").read_text())
    trial = json.loads((directory / "per_image.json").read_text())
    if trial["sample_names"] != baseline["sample_names"] or len(trial["sample_names"]) != 1000:
        raise ValueError("Inconsistent Axis image order")
    results = dict(step=record["step"], weights=record["weights"], reference="0133")
    for metric in ("psnr", "mse", "ciede2000"):
        delta = np.asarray(trial[metric]) - baseline[metric]
        if delta.shape != (1000,) or not np.isfinite(delta).all():
            raise ValueError(f"Invalid per-photo {metric}")
        improvement = delta if metric == "psnr" else -delta
        results[metric] = dict(
            mean=float(delta.mean()),
            median=float(np.median(delta)),
            se=float(delta.std(ddof=1) / math.sqrt(len(delta))),
            improved=int((improvement > 0).sum()),
            unchanged=int((improvement == 0).sum()),
            worst=trial["sample_names"][int(improvement.argmin())],
            worst_delta=float(delta[improvement.argmin()]),
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    progress, state = check_state(paths)
    if not args.live and not (progress.finished and paths.training_done.exists()):
        raise ValueError("Waiting for the terminal evaluation")
    rows, references = events(paths, progress)
    config = state["config"]
    key = {"rgb": "patch_fid", "alpha": "composite_patch_fid", "joint": "joint_score"}[
        config["stage"]
    ]
    if progress.best is not None:
        best = min((row for row in rows if row["weights"] == "raw"), key=lambda row: row[key])
        if (best[key], best["step"]) != (progress.best, progress.best_step):
            raise ValueError("Best snapshot does not match the validation history")
    if rows:
        path = paths.root / "evaluation_history.csv"
        with path.with_suffix(".tmp").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix(".tmp").replace(path)
    uploads = remote(paths, progress, rows, args.download) if args.remote or args.download else []
    result = dict(
        run=args.run_name,
        step=progress.step,
        samples=progress.samples,
        state=state,
        evaluations=len(rows),
        reference_scalars=references,
        uploads=uploads,
        selected_axis=image_changes(paths, config["stage"]) if progress.finished else {},
        finished=progress.finished,
    )
    write_json(paths.root / "audit.json", result)
    print(
        "Verified",
        args.run_name,
        "step",
        progress.step,
        "counts",
        progress.samples,
        "evaluations",
        len(rows),
        "best",
        progress.best,
        "uploads verified",
        len(uploads),
        flush=True,
    )


if __name__ == "__main__":
    main()
