"""Atomic recovery state, inference snapshots and durable work queues."""

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as distributed
from safetensors.torch import save_file

from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.pretrain.config import (
    FULL_HOURS,
    REUSE,
    TEACHER_HASH,
    TRAIN_SECONDS,
    WINDOW,
    read_json,
    write_json,
)
from stdev.storage.checkpoints import latest_checkpoint
from stdev.training.ema import ModelEMA
from stdev.training.run_paths import RunPaths


@dataclass
class Clock:
    step: int = 0
    images: int = 0
    tokens: int = 0
    seconds: float = 0.0
    rollbacks: int = 0

    @property
    def window(self) -> int:
        return self.images // (REUSE * WINDOW)


def publish_cursor(data: RunPaths, paths: RunPaths, clock: Clock) -> None:
    retained = sorted(paths.checkpoints.glob("checkpoint_*.pt"))[-2:]
    oldest = min(
        [clock.window]
        + [read_json(p.with_suffix(".json")).get("window", clock.window) for p in retained]
    )
    write_json(data.root / "cursor.json", dict(images=clock.images, oldest=oldest, step=clock.step))


def status(paths: RunPaths, clock: Clock, phase: str, **details: object) -> None:
    write_json(
        paths.root / "status.json",
        dict(
            phase=phase,
            updated=time.time(),
            **asdict(clock),
            window=clock.window,
            hours=clock.seconds / 3600,
            remaining_hours=max(0, TRAIN_SECONDS - clock.seconds) / 3600,
            **details,
        ),
    )


def enqueue_upload(paths: RunPaths, path: Path) -> None:
    spool = paths.checkpoints / "upload"
    spool.mkdir(exist_ok=True)
    try:
        os.link(path, spool / path.name)
    except FileExistsError:
        pass


def checkpoint(
    paths: RunPaths,
    data: RunPaths,
    clock: Clock,
    index: int,
    model: AyUpscaler,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    statistics: dict[str, torch.Tensor],
    upload: bool,
    manage_cursor: bool,
) -> None:
    """Save every rank's CUDA generator and the model with common [1,48,1,1] FP32 statistics."""
    world = distributed.get_world_size()
    generator = torch.cuda.get_rng_state().cuda()
    states = torch.empty(world * generator.numel(), device="cuda", dtype=torch.uint8)
    distributed.all_gather_into_tensor(states, generator)
    if distributed.get_rank():
        return
    path = paths.checkpoints / f"checkpoint_{clock.step:09d}.pt"
    temporary = path.with_suffix(".tmp")
    if not path.exists():
        payload = dict(
            schema=1,
            state=asdict(clock),
            index=index,
            world=world,
            model_config=asdict(model.config),
            teacher_sha256=TEACHER_HASH,
            model=model.state_dict(),
            ema=ema.ema_model.state_dict(),
            optimizer=optimizer.state_dict(),
            statistics=statistics,
            cuda_rng=states.cpu().view(world, -1),
            cpu_rng=torch.get_rng_state(),
            producer=read_json(data.producer_state),
            training_seconds=TRAIN_SECONDS,
            reuse=REUSE,
            window_size=WINDOW,
            data_run=data.root.name,
            upload=upload,
        )
        with temporary.open("wb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    write_json(path.with_suffix(".json"), dict(**asdict(clock), window=clock.window, upload=upload))
    if upload:
        enqueue_upload(paths, path)
    for old in sorted(paths.checkpoints.glob("checkpoint_*.pt"))[:-2]:
        old.unlink()
        old.with_suffix(".json").unlink(missing_ok=True)
    if manage_cursor:
        publish_cursor(data, paths, clock)
    print("saved", path.name, "upload", upload, flush=True)


def restore(
    paths: RunPaths,
    data: RunPaths,
    index: int,
    model: AyUpscaler,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    statistics: dict[str, torch.Tensor],
) -> tuple[Clock, torch.Tensor | None]:
    """Load common [1,48,1,1] statistics and return the local uint8 CUDA RNG state [N]."""
    path = latest_checkpoint(paths.checkpoints)
    if not path:
        return Clock(), None
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        saved["schema"],
        saved["world"],
        saved["index"],
        saved["training_seconds"],
        saved["reuse"],
        saved["window_size"],
        saved["teacher_sha256"],
        saved["data_run"],
    ) != (
        1,
        distributed.get_world_size(),
        index,
        TRAIN_SECONDS,
        REUSE,
        WINDOW,
        TEACHER_HASH,
        data.root.name,
    ):
        raise ValueError("Checkpoint recipe mismatch")
    model.load_state_dict(saved["model"])
    ema.ema_model.load_state_dict(saved["ema"])
    optimizer.load_state_dict(saved["optimizer"])
    clock = Clock(**saved["state"])
    if read_json(paths.root / "status.json").get("step", 0) > clock.step:
        clock.rollbacks += 1
    ema.updates = clock.step
    for key in statistics:
        statistics[key].copy_(saved["statistics"][key])
    torch.set_rng_state(saved["cpu_rng"])
    return clock, saved["cuda_rng"][distributed.get_rank()].clone()


def snapshot(
    paths: RunPaths,
    clock: Clock,
    index: int,
    model: AyUpscaler,
    ema: ModelEMA,
    statistics: dict[str, torch.Tensor],
) -> Path:
    """Store BF16 raw and EMA weights together with the four FP32 [1,48,1,1] calibration vectors."""
    path = paths.snapshots / f"step_{clock.step:09d}.safetensors"
    if not path.exists():
        tensors = {f"stats.{key}": value.cpu().contiguous() for key, value in statistics.items()}
        for prefix, network in (("raw", model), ("ema", ema.ema_model)):
            for name, value in network.state_dict().items():
                if value.is_floating_point():
                    value = value.bfloat16()
                tensors[f"{prefix}.{name}"] = value.cpu().contiguous()
        temporary = path.with_suffix(".tmp")
        save_file(
            tensors,
            temporary,
            metadata={
                "steppe": json.dumps(
                    dict(
                        **asdict(clock),
                        index=index,
                        teacher_sha256=TEACHER_HASH,
                        model_config=asdict(model.config),
                    )
                )
            },
        )
        temporary.replace(path)
    for old in sorted(paths.snapshots.glob("step_*.safetensors"))[:-2]:
        old.unlink()
    return path


def queue_checks(
    paths: RunPaths,
    clock: Clock,
    snap: Path,
    hour: int,
    requests: list[Path],
) -> None:
    queue = paths.root / "jobs"
    queue.mkdir(exist_ok=True)
    if hour:
        checks = ["visual"]
        if hour in FULL_HOURS:
            checks.append("axis")
        label = f"hour_{hour:02d}"
        if hour in FULL_HOURS:
            try:
                os.link(snap, paths.snapshots / f"{label}.safetensors")
            except FileExistsError:
                pass
        submit(paths, clock, snap, label, checks, ["raw"], final=hour == 48)
    for path in requests:
        request = read_json(path)
        submit(paths, clock, snap, path.stem, request["checks"], request["weights"])
        path.unlink(missing_ok=True)


def submit(
    paths: RunPaths,
    clock: Clock,
    snap: Path,
    label: str,
    checks: list[str],
    weights: list[str],
    final: bool = False,
) -> None:
    """Pin evaluated weights until all components of a job have succeeded."""
    if Path(label).name != label or not label or label in {".", ".."}:
        raise ValueError(label)
    if not set(checks) <= {"visual", "axis"} or not set(weights) <= {"raw", "ema"}:
        raise ValueError("Invalid benchmark job")
    queue = paths.root / "jobs"
    queue.mkdir(exist_ok=True)
    tasks = [(check, weight) for check in checks for weight in weights]
    if final:
        tasks.append(("axis", "ema"))
    job = queue / f"{label}.json"
    if job.is_file() or (paths.benchmarks / label / "done.json").is_file():
        return
    target = queue / f"{label}.safetensors"
    temporary = queue / f".{label}.{os.getpid()}.tmp"
    os.link(snap, temporary)
    temporary.replace(target)
    write_json(
        job,
        dict(label=label, tasks=tasks, step=clock.step, seconds=clock.seconds, created=time.time()),
    )
    print("queued", label, tasks, flush=True)
