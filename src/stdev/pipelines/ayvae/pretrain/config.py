"""Fixed-time mixed RGBA production recipe and its on-disk protocol."""

import json
import os
import time
from pathlib import Path

from stdev.paths import BENCHMARK_DATA_DIRECTORY, EXPORTS_DIRECTORY
from stdev.pipelines.ayvae.scaling import DATA, checkpoint_count, schedule
from stdev.training.run_paths import RunPaths

RUN = "ayvae_pretrain_v1"
TRAINING_DEVICES = (0, 1, 2, 4, 5, 6, 7)
TRAINERS = len(TRAINING_DEVICES)
ENCODER = 3
BASE_MODEL = 15
TRAIN_SECONDS = 48 * 3600
FULL_HOURS = (1, 12, 24, 48)
SAVE_SECONDS = 1800
UPLOAD_SECONDS = 10800
TEACHER = EXPORTS_DIRECTORY / "steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors"
TEACHER_HASH = "15ca87961ba7f9fefbf3b46fa65ac01ae065e3a4c70cde743291f0ebdac364d7"
STATISTICS = DATA / "stats.safetensors"
AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae"
QUOTAS = {
    "4klsdb": (2, 2, 2, 2, 7, 21, 33, 43),
    "relaion": (5, 3, 6, 8, 24, 30, 23, 13),
    "danbooru": (12, 8, 18, 44, 25, 5, 0, 0),
    "prism": (37, 43, 30, 2, 0, 0, 0, 0),
}
MULTIPLIER = 8
WINDOW = 448 * MULTIPLIER
REUSE = 4
AHEAD = 3
SEED_WINDOWS = 2
assert {sum(row) for row in QUOTAS.values()} == {112}
assert {sum(column) for column in zip(*QUOTAS.values(), strict=True)} == {56}


def activation_checkpoints(index: int, tokens: int) -> int:
    """Use a 12 GiB activation budget for the 24-block base network on the 32 GiB cards."""
    if index != BASE_MODEL:
        return checkpoint_count(index, tokens)
    return max(0, 24 - (12 * 2**30) // (tokens * 1152 * 70))


def training_schedule(seconds: float) -> tuple[int, float]:
    """Return images per rank and learning rate on the synchronized active clock."""
    count, rate = schedule(min(seconds / TRAIN_SECONDS, 1.0))
    return count // TRAINERS, rate


def milestones(before: float, after: float) -> tuple[bool, bool, int]:
    """Crossing a time boundary fires once, including after a resume."""
    hour = int(after // 3600) if after // 3600 > before // 3600 else 0
    return (
        after // SAVE_SECONDS > before // SAVE_SECONDS,
        after // UPLOAD_SECONDS > before // UPLOAD_SECONDS,
        hour,
    )


def write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(f".{os.getpid()}.{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def window_directory(data: RunPaths, index: int) -> Path:
    return data.cache / f"{index:08d}"


def write_schedule(paths: RunPaths) -> None:
    """Save human-readable event times and LR breakpoints from the actual schedule."""
    boundaries = [0, 0.05, 0.4, 0.5, 1.0]
    points = []
    for fraction in boundaries:
        seconds = int(fraction * TRAIN_SECONDS)
        accumulation, rate = training_schedule(seconds)
        points.append(dict(seconds=seconds, batch=accumulation * TRAINERS, learning_rate=rate))
    hours = list(range(1, TRAIN_SECONDS // 3600 + 1))
    write_json(
        paths.root / "schedule.json",
        dict(
            training_seconds=TRAIN_SECONDS,
            training_devices=TRAINING_DEVICES,
            encoding_and_evaluation_device=ENCODER,
            parameters=502302560,
            width=1152,
            depth=24,
            teacher_sha256=TEACHER_HASH,
            rgba_channels=[32, 16],
            hff_dropout=0.1,
            input_corruption=0.2,
            window_pairs=WINDOW,
            presentations_per_pair=REUSE,
            area_counts_by_source={
                source: [value * MULTIPLIER for value in row] for source, row in QUOTAS.items()
            },
            lr_and_batch=points,
            local_checkpoint_seconds=SAVE_SECONDS,
            upload_hours=[hour for hour in hours if hour * 3600 % UPLOAD_SECONDS == 0],
            visual_raw_hours=hours,
            axis_raw_hours=FULL_HOURS,
            axis_ema_hours=[hours[-1]],
        ),
    )
