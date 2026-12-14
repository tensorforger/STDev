"""Resume CUDA graphs without replacing any captured optimizer or parameter storage."""

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.distributed as distributed

from stdev.pipelines.vae.engine import Engine, rank, world
from stdev.storage.checkpoints import CHECKPOINT_BUCKET, latest_checkpoint, start_checkpoint_upload
from stdev.storage.client import get_s3_client
from stdev.training.run_paths import RunPaths


@dataclass
class Progress:
    step: int = 0
    elapsed: float = 0.0
    trained: float = 0.0
    next_evaluation: int = 600
    next_upload: int = 3600
    upload_step: int = 0
    best: float | None = None
    best_step: int = 0
    best_time: float = 0.0
    decay_start: float | None = None
    decay_duration: float = 3600.0
    training_budget: float | None = None
    samples: dict[str, int] = field(default_factory=dict)
    finished: bool = False

    def observe(self, score: float, timestamp: float) -> bool:
        if self.best is None or score < self.best:
            self.best, self.best_step, self.best_time = score, self.step, timestamp
            return True
        if (
            timestamp - self.best_time >= 3600
            and self.decay_start is None
            and self.training_budget is None
        ):
            self.decay_start = self.elapsed
        return False

    def factor(self, active: float | None = None) -> float:
        if self.decay_start is None:
            if self.training_budget is not None:
                used = self.trained if active is None else active
                return min(1.0, max(0.01, 2 * (1 - used / self.training_budget)))
            return 1.0
        return min(1.0, max(0.01, 1.0 - (self.elapsed - self.decay_start) / self.decay_duration))

    def done(self, active: float | None = None) -> bool:
        if self.training_budget is not None and self.decay_start is None:
            used = self.trained if active is None else active
            return used >= self.training_budget
        return (
            self.decay_start is not None and self.elapsed >= self.decay_start + self.decay_duration
        )


def read(paths: RunPaths) -> tuple[Progress, dict | None]:
    latest = latest_checkpoint(paths.checkpoints)
    if not latest:
        return Progress(), None
    payload = torch.load(latest, mmap=True, weights_only=True, map_location="cpu")
    return Progress(**payload["progress"]), payload


def restore(engine: Engine, payload: dict) -> None:
    if payload["model_config"] != engine.stage.config:
        raise ValueError(
            f"Different configuration: {payload['model_config']} vs {engine.stage.config}"
        )
    engine.stage.model.load_state_dict(payload["model"])
    if engine.ema is not None:
        engine.ema.load_state_dict(payload["ema"])
    states = payload["optimizer"]
    for group, saved in zip(engine.optimizer.param_groups, states["param_groups"], strict=True):
        for parameter, identifier in zip(group["params"], saved["params"], strict=True):
            current = engine.optimizer.state[parameter]
            previous = states["state"][identifier]
            assert current.keys() == previous.keys()
            for name in current:
                current[name].copy_(previous[name])
    if len(payload["rng"]) != world():
        raise ValueError("Restore with the same number of training ranks")
    torch.cuda.set_rng_state(payload["rng"][rank()])
    torch.cuda.synchronize()


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save(paths: RunPaths, progress: Progress, engine: Engine, best: bool = False) -> Path:
    state = torch.cuda.get_rng_state().cuda()
    states = [torch.empty_like(state) for _ in range(world())]
    if world() > 1:
        distributed.all_gather(states, state)
    else:
        states = [state]
    checkpoint = paths.checkpoints / f"checkpoint_{progress.step:09d}.pt"
    if rank() == 0:
        model = engine.stage.model.state_dict()
        weights = dict(
            model=model,
            ema=engine.ema.state_dict(),
            model_config=engine.stage.config,
            step=progress.step,
            progress=asdict(progress),
        )
        atomic_save(
            dict(
                **weights,
                optimizer=engine.optimizer.state_dict(),
                rng=[item.cpu() for item in states],
            ),
            checkpoint,
        )
        if best:
            atomic_save(weights, paths.snapshots / "best.pt")
        if progress.finished:
            atomic_save(weights, paths.snapshots / "final.pt")
        for old in sorted(paths.checkpoints.glob("checkpoint_*.pt"))[:-3]:
            old.unlink()
        (paths.root / "progress.json").write_text(json.dumps(asdict(progress), indent=2))
        print("saved", checkpoint, flush=True)
    if world() > 1:
        distributed.barrier()
    return checkpoint


class Uploads:
    """Let training continue during R2 writes, then confirm the remote object size."""

    def __init__(self, paths: RunPaths) -> None:
        self.paths = paths
        self.pending: list[tuple[Path, int, threading.Thread]] = []

    def upload(self, path: Path) -> None:
        if rank() == 0:
            worker = start_checkpoint_upload(path, self.paths.root.name, kept_uploads=24)
            self.pending.append((path, path.stat().st_size, worker))

    def recover(self, progress: Progress) -> None:
        """Repeat an interrupted transfer after the local save advanced the schedule."""
        step = progress.step if progress.finished else progress.upload_step
        if rank() != 0 or not step:
            return
        path = self.paths.checkpoints / f"checkpoint_{step:09d}.pt"
        key = f"{self.paths.root.name}/{path.name}"
        journal = self.paths.root / "uploads.jsonl"
        if journal.exists() and any(
            json.loads(line)["key"] == key for line in journal.read_text().splitlines()
        ):
            return
        print("Recovering R2 upload", key, flush=True)
        self.upload(path)

    def verify(self, block: bool = False) -> None:
        while self.pending and (block or not self.pending[0][2].is_alive()):
            path, size, worker = self.pending.pop(0)
            worker.join()
            key = f"{self.paths.root.name}/{path.name}"
            for attempt in range(3):
                try:
                    info = get_s3_client().head_object(Bucket=CHECKPOINT_BUCKET, Key=key)
                    if info["ContentLength"] == size:
                        with (self.paths.root / "uploads.jsonl").open("a") as stream:
                            stream.write(
                                json.dumps(
                                    dict(key=key, size=size, time=time.time(), etag=info["ETag"])
                                )
                                + "\n"
                            )
                        print("R2 verified", key, size, flush=True)
                        break
                except Exception as error:
                    print("R2 verification", key, type(error).__name__, flush=True)
                if attempt < 2:
                    start_checkpoint_upload(path, self.paths.root.name, kept_uploads=24).join()
            else:
                raise RuntimeError(f"Could not verify {key} on R2")
