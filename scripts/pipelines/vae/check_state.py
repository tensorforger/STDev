"""Exercise wall-clock policies and a complete selection, backup and recovery without GPUs."""

import io
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from botocore.response import StreamingBody
from safetensors.torch import save_file

from stdev.paths import TRAINING_RUNS_DIRECTORY
from stdev.pipelines.vae.checkpoint import Progress, Uploads, read
from stdev.pipelines.vae.model import digest
from stdev.pipelines.vae.pins import (
    restore_bundle,
    restore_selection,
    upload_bundle,
    upload_selection,
)
from stdev.pipelines.vae.selection import load_state, select, selection, write_json
from stdev.training.run_paths import RunPaths
from stdev.vaes.steppe_rgba_vae import DECODER_FORMAT, FORMAT


class MemoryStore:
    """Small in-memory object store for the selection read-back test."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_file(self, file: str, bucket: str, key: str) -> None:
        self.objects[bucket, key] = Path(file).read_bytes()

    def download_file(self, bucket: str, key: str, file: str) -> None:
        Path(file).write_bytes(self.objects[bucket, key])

    def head_object(self, Bucket: str, Key: str) -> dict:
        return dict(ContentLength=len(self.objects[Bucket, Key]), ETag="memory-check")

    def list_objects_v2(self, Bucket: str, Prefix: str) -> dict:
        return dict(
            Contents=[
                dict(Key=key)
                for bucket, key in self.objects
                if bucket == Bucket and key.startswith(Prefix)
            ]
        )

    def get_object(self, Bucket: str, Key: str) -> dict:
        content = self.objects[Bucket, Key]
        return dict(Body=StreamingBody(io.BytesIO(content), len(content)))

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
        if ContentType != "application/json":
            raise ValueError(ContentType)
        self.objects[Bucket, Key] = Body


def schedules(paths: RunPaths) -> None:
    progress = Progress()
    for slot, score in enumerate(
        [0.40, 0.39, 0.39, 0.42, 0.41, 0.38, 0.38, 0.39, 0.40, 0.42, 0.39, 0.38], start=1
    ):
        progress.step = 4096 * slot
        progress.elapsed = 600 * slot + 47
        progress.observe(score, 600 * slot)
        if slot < 12:
            assert progress.decay_start is None
        if slot == 9:
            torch.save(
                dict(progress=asdict(progress)), paths.checkpoints / "checkpoint_000036864.pt"
            )
            previous = asdict(progress)
            progress, _ = read(paths)
            assert asdict(progress) == previous
    assert progress.best_step == 24576 and progress.best_time == 3600
    assert progress.decay_start == 7247 and progress.factor() == 1
    progress.elapsed += 1800
    assert not progress.done() and progress.factor() == 0.5
    progress.observe(0.36, 9000)
    progress.elapsed += 1800
    assert progress.done() and progress.factor() == 0.01 and progress.best == 0.36
    timed = Progress(elapsed=9500, training_budget=7200)
    timed.observe(0.33, 600)
    timed.observe(0.35, 4200)
    assert timed.decay_start is None
    assert timed.factor(3600) == 1 and timed.factor(5400) == 0.5
    assert not timed.done(7199) and timed.done(7200) and timed.factor(7200) == 0.01
    print("Schedule and interrupted plateau passed")


def snapshots(paths: RunPaths) -> None:
    for label, step in (("best", 40), ("final", 80)):
        model = torch.full((4, 4, 3, 3), float(step)).contiguous(memory_format=torch.channels_last)
        torch.save(
            dict(
                step=step,
                model_config=dict(stage="rgb"),
                model=dict(conv=model),
                ema=dict(conv=model * 2),
            ),
            paths.snapshots / f"{label}.pt",
        )
    for step, weights, score in ((40, "raw", 0.32), (80, "raw", 0.33), (80, "ema", 0.31)):
        target = paths.root / "evaluations" / f"step_{step:09d}_{weights}"
        target.mkdir(exist_ok=True, parents=True)
        write_json(
            target / "metrics.json",
            dict(settings=dict(step=step, weights=weights), quality=dict(patch_fid=score)),
        )
    paths.training_done.touch()


def interrupted_upload(paths: RunPaths) -> None:
    """Simulate a restart between saving each scheduled checkpoint and completing its upload."""
    remote = MemoryStore()
    progress = Progress(step=43000, upload_step=42000, next_upload=7200)
    with (
        patch("stdev.pipelines.vae.checkpoint.rank", return_value=0),
        patch("stdev.pipelines.vae.checkpoint.get_s3_client", return_value=remote),
        patch("stdev.storage.checkpoints.get_s3_client", return_value=remote),
    ):
        for step in (42000, 43000):
            progress.finished = step == progress.step
            name = f"checkpoint_{step:09d}.pt"
            path = paths.checkpoints / name
            torch.save(dict(step=step), path)
            uploader = Uploads(paths)
            uploader.recover(progress)
            uploader.verify(block=True)
            assert remote.objects["checkpoints", f"{paths.root.name}/{name}"] == path.read_bytes()
            uploader.recover(progress)
            assert not uploader.pending
    records = [json.loads(line) for line in (paths.root / "uploads.jsonl").read_text().splitlines()]
    assert [row["key"] for row in records] == [
        f"{paths.root.name}/checkpoint_{step:09d}.pt" for step in (42000, 43000)
    ]
    print("Interrupted hourly and terminal upload recovery passed")


def recovery(paths: RunPaths, exports: Path) -> None:
    run = paths.root.name
    result = select(run)
    assert result["step"] == 80 and result["weights"] == "ema"
    assert (load_state(result)["conv"] == 160).all()
    assert select(run) == result
    remote = MemoryStore()
    with (
        patch("stdev.pipelines.vae.pins.get_s3_client", return_value=remote),
        patch("stdev.storage.checkpoints.get_s3_client", return_value=remote),
    ):
        assert upload_selection(run) == result
        file = exports / result["file"]
        file.unlink()
        (paths.root / "selected.json").unlink()
        assert restore_selection(run) == result
        assert (load_state(selection(run))["conv"] == 160).all()
        file.write_bytes(b"corrupt")
        try:
            selection(run)
        except ValueError:
            pass
        else:
            raise AssertionError("Corruption accepted")
    report = paths.root / "evaluations" / "step_000000080_ema" / "metrics.json"
    changed = json.loads(report.read_text())
    changed["quality"]["patch_fid"] = 0.34
    write_json(report, changed)
    result = select(run)
    assert result["step"] == 40 and result["weights"] == "raw"
    assert (load_state(result)["conv"] == 40).all()
    print("Best raw, final EMA, repeatability, offline restore and corruption checks passed")


def bundle_recovery(exports: Path) -> None:
    """Roundtrip teacher, joint and standalone decoder files through the same transfer code."""
    remote = MemoryStore()
    with (
        patch("stdev.pipelines.vae.pins.get_s3_client", return_value=remote),
        patch("stdev.storage.checkpoints.get_s3_client", return_value=remote),
    ):
        for preset, owner, version in (
            ("teacher", "alpha", FORMAT),
            ("wit", "decoder", FORMAT),
            ("preview", "decoder", DECODER_FORMAT),
        ):
            prefix = "decoder_" if version == DECODER_FORMAT else ""
            path = exports / f"steppe_rgba_{prefix}{preset}_bf16.safetensors"
            manifest = path.with_suffix(".json")
            run = f"vae_{owner}_test"
            metadata = dict(format=version, preset=preset, weights={owner: dict(run=run)})
            save_file(
                {"layer": torch.eye(4)}, path, metadata={"stdev_steppe": json.dumps(metadata)}
            )
            record = dict(
                file=path.name, bytes=path.stat().st_size, sha256=digest(path), **metadata
            )
            write_json(manifest, record)
            assert upload_bundle(run, path) == record
            path.unlink()
            manifest.unlink()
            assert restore_bundle(run, path) == record
            assert json.loads(manifest.read_text()) == record
            try:
                upload_bundle("other", path)
            except ValueError:
                pass
            else:
                raise AssertionError("Wrong owning run accepted")
            write_json(manifest, dict(record, preset="small"))
            try:
                upload_bundle(run, path)
            except ValueError:
                pass
            else:
                raise AssertionError("Tampered VAE metadata accepted")
    print("Teacher, joint VAE and standalone decoder recovery passed")


def main() -> None:
    TRAINING_RUNS_DIRECTORY.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="vae_checks_", dir=TRAINING_RUNS_DIRECTORY) as root:
        paths = RunPaths(Path(root))
        paths.create()
        schedules(paths)
        interrupted_upload(paths)
        snapshots(paths)
        exports = paths.root / "exports"
        with (
            patch("stdev.pipelines.vae.selection.EXPORTS_DIRECTORY", exports),
            patch("stdev.pipelines.vae.pins.EXPORTS_DIRECTORY", exports),
        ):
            recovery(paths, exports)
            bundle_recovery(exports)


if __name__ == "__main__":
    main()
