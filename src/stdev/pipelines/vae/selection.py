"""Pin evaluated weights and trace every downstream model to its actual parents."""

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from stdev.paths import EXPORTS_DIRECTORY, research_run_directory
from stdev.pipelines.vae.model import LocalKVAE, digest, verify_file
from stdev.training.run_paths import training_run_paths

ARCHIVE = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
ARCHIVE_HASH = "385f2e47bee090ec9f808ac88976d12107d02836f911b454bcb8997b55d856b3"
ALPHA_ARCHIVE = research_run_directory("ar10_rgba", "run_0042") / "checkpoints" / "model.pt"
ALPHA_ARCHIVE_HASH = "79a458719a5318927995bbe488b03a773d3983779d57a09a71dc36a25fd0e41a"


def write_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def select(run: str, metric: str | None = None) -> dict:
    """Compare the best periodic raw snapshot to both terminal evaluations."""
    paths = training_run_paths(run)
    if not paths.training_done.is_file():
        raise ValueError(f"{run} has no verified terminal checkpoint")
    candidates = []
    for snapshot, weights in (("best", "raw"), ("final", "raw"), ("final", "ema")):
        path = paths.snapshots / f"{snapshot}.pt"
        payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if metric is None:
            metric = {"rgb": "patch_fid", "alpha": "composite_patch_fid", "joint": "joint_score"}[
                payload["model_config"]["stage"]
            ]
        step = payload["step"]
        report = paths.root / "evaluations" / f"step_{step:09d}_{weights}" / "metrics.json"
        record = json.loads(report.read_text())
        if record["settings"]["step"] != step or record["settings"]["weights"] != weights:
            raise ValueError(f"Stale scores for {path}")
        value = record["quality"][metric]
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {metric} in {report}")
        candidates.append(dict(snapshot=snapshot, step=step, weights=weights, score=value))
    selected = min(candidates, key=lambda row: (row["score"], -row["step"]))
    path = paths.snapshots / (selected["snapshot"] + ".pt")
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    label, step = selected["weights"], selected["step"]
    if payload["model_config"].get("tiny") or payload["model_config"].get("smoke_pairs"):
        raise ValueError("A smoke test cannot become a production parent")
    state = payload["model" if label == "raw" else "ema"]
    metadata = dict(
        run=run,
        step=step,
        weights=label,
        metric=metric,
        score=selected["score"],
        model_config=payload["model_config"],
    )
    EXPORTS_DIRECTORY.mkdir(exist_ok=True, parents=True)
    target = EXPORTS_DIRECTORY / f"steppe_{run}_{label}_step{step}.safetensors"
    temporary = target.with_suffix(".tmp")
    save_file(
        {name: tensor.contiguous() for name, tensor in state.items()},
        temporary,
        metadata={"stdev": json.dumps(metadata, sort_keys=True)},
    )
    reloaded = load_file(temporary)
    if state.keys() != reloaded.keys() or not all(
        torch.equal(tensor, reloaded[name]) for name, tensor in state.items()
    ):
        raise ValueError("Exported tensors differ from the selected snapshot")
    checksum = digest(temporary)
    if target.exists() and digest(target) != checksum:
        raise ValueError(f"Existing pinned file differs from {path}")
    temporary.replace(target)
    result = dict(**metadata, file=target.name, sha256=checksum, candidates=candidates)
    write_json(paths.root / "selected.json", result)
    return result


def selection(run: str) -> dict:
    """Return a verified selection for a production run or the historical control."""
    if run == "0133":
        verify_file(ARCHIVE, ARCHIVE_HASH)
        return dict(
            run=run, step=46960, weights="raw", sha256=ARCHIVE_HASH, model_config=dict(stage="rgb")
        )
    if run == "0042":
        verify_file(ALPHA_ARCHIVE, ALPHA_ARCHIVE_HASH)
        return dict(
            run=run,
            step=14960,
            weights="raw",
            sha256=ALPHA_ARCHIVE_HASH,
            model_config=dict(stage="alpha", rgb_sha256=ARCHIVE_HASH),
        )
    record = json.loads((training_run_paths(run).root / "selected.json").read_text())
    if record["run"] != run:
        raise ValueError(f"Unexpected selection for {run}")
    verify_file(EXPORTS_DIRECTORY / record["file"], record["sha256"])
    return record


def load_state(record: dict) -> dict[str, torch.Tensor]:
    """CPU contiguous weight tensors, in the original FP32 training units."""
    if record["run"] == "0133":
        return torch.load(ARCHIVE, map_location="cpu", weights_only=True, mmap=True)
    if record["run"] == "0042":
        pair = torch.load(ALPHA_ARCHIVE, map_location="cpu", weights_only=True, mmap=True)
        return {
            key.removeprefix("alpha."): tensor
            for key, tensor in pair.items()
            if key.startswith("alpha.")
        }
    return load_file(EXPORTS_DIRECTORY / record["file"])


def rgb_model(record: dict) -> LocalKVAE:
    if record["model_config"]["stage"] != "rgb":
        raise ValueError(f"Expected an RGB checkpoint, got {record['run']}")
    model = LocalKVAE()
    model.load_state_dict(load_state(record), strict=True)
    return model.eval().requires_grad_(False)
