"""Token-weighted losses, coverage and throughput on the shared DDP clock."""

import json
import shutil
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as distributed
from torch.utils.tensorboard import SummaryWriter

from stdev.pipelines.ayvae.cache import SOURCES, Row
from stdev.pipelines.ayvae.pretrain.config import REUSE, TRAIN_SECONDS, WINDOW, read_json
from stdev.pipelines.ayvae.pretrain.state import Clock, status
from stdev.pipelines.flux2.pretrain.config import SOURCE_VARIANTS
from stdev.training.run_paths import RunPaths


class Metrics:
    def __init__(self, paths: RunPaths, data: RunPaths, clock: Clock) -> None:
        self.paths = paths
        self.data = data
        self.world = distributed.get_world_size()
        self.writer = (
            SummaryWriter(
                str(paths.tensorboard),
                flush_secs=15,
                purge_step=clock.step + 1 if clock.step else None,
            )
            if distributed.get_rank() == 0
            else None
        )
        self.frames = []
        self.attributes = []
        self.norms = []
        self.since = clock.seconds
        self.first_step = clock.step
        self.host = 0.0

    def record(self, row: Row, frame: torch.Tensor, checkpointed: int) -> None:
        """Store five scalars [5] for total, RGB, alpha, sigma and HFF availability."""
        self.frames.append(frame)
        self.attributes.append(
            [
                row.tokens,
                row.width,
                row.height,
                row.hff,
                SOURCES.index(row.name),
                SOURCE_VARIANTS.index(row.variant),
                checkpointed,
            ]
        )

    def gather(self, values: torch.Tensor) -> np.ndarray:
        """All ranks' [N,D] values concatenated to CPU [world*N,D]."""
        merged = torch.empty(
            (len(values) * self.world, values.shape[1]), dtype=values.dtype, device=values.device
        )
        distributed.all_gather_into_tensor(merged, values.contiguous())
        return merged.cpu().numpy()

    def log(self, clock: Clock, accumulation: int, rate: float) -> None:
        if not self.frames:
            return
        attributes = torch.tensor(self.attributes, device="cuda", dtype=torch.float32)
        values = self.gather(torch.cat([torch.stack(self.frames), attributes], dim=1))
        stats = self.gather(
            torch.tensor(
                [
                    [
                        self.host,
                        torch.cuda.max_memory_allocated() / 2**30,
                        torch.cuda.max_memory_reserved() / 2**30,
                    ]
                ],
                device="cuda",
            )
        )
        gradients = torch.stack(self.norms).cpu().numpy()
        elapsed = clock.seconds - self.since
        updates = clock.step - self.first_step
        if self.writer is not None:
            (
                loss,
                rgb,
                opacity,
                sigma,
                mask,
                tokens,
                width,
                height,
                hff,
                source,
                corruption,
                blocks,
            ) = values.T
            amount = int(tokens.sum(dtype=np.float64))
            shape = tokens.reshape(self.world, -1)
            consumed = clock.window * WINDOW + min(WINDOW, clock.images % (WINDOW * REUSE))
            scalars = {
                "train/loss": np.average(loss, weights=tokens),
                "train/rgb_loss": np.average(rgb, weights=tokens),
                "train/alpha_loss": np.average(opacity, weights=tokens),
                "train/lr": rate,
                "train/grad_norm_mean": gradients.mean(),
                "train/grad_norm_max": gradients.max(),
                "train/clipped_share": (gradients > 1).mean(),
                "train/accumulation": accumulation,
                "train/batch_images": accumulation * self.world,
                "train/batch_tokens": amount / updates,
                "progress/hours": clock.seconds / 3600,
                "progress/remaining_hours": max(0, TRAIN_SECONDS - clock.seconds) / 3600,
                "progress/tokens": clock.tokens,
                "progress/images": clock.images,
                "progress/unique_pairs": consumed,
                "progress/reuse": clock.images / max(1, consumed),
                "progress/window": clock.window,
                "speed/tokens_per_second": amount / elapsed,
                "speed/tokens_per_second_per_gpu": amount / elapsed / self.world,
                "speed/images_per_second": len(loss) / elapsed,
                "speed/step_seconds": elapsed / updates,
                "speed/rank_area_imbalance": (shape.max(0) / shape.mean(0)).mean(),
                "speed/loader_ms": 1000 * stats[:, 0].max() / updates,
                "memory/peak_gib": stats[:, 1].max(),
                "memory/reserved_gib": stats[:, 2].max(),
                "memory/checkpointed_blocks": blocks.mean(),
                "memory/disk_free_gib": shutil.disk_usage(self.paths.root).free / 2**30,
                "data/hff": hff.mean(),
                "data/hff_null": 1 - mask.mean(),
                "data/corruption": (corruption != SOURCE_VARIANTS.index("bilinear")).mean(),
                "data/area_mp": (tokens * 64 / 1e6).mean(),
                "data/shape_count": len(set(zip(width, height))),
                "data/portrait": (height > width).mean(),
                "data/landscape": (height < width).mean(),
                "data/square": (height == width).mean(),
                "data/extreme_aspect": (np.maximum(height / width, width / height) >= 2).mean(),
            }
            axes = [
                ("source", source, SOURCES),
                ("conditioning", mask, ["null", "hff"]),
                ("corruption", corruption, SOURCE_VARIANTS),
                (
                    "area",
                    np.clip(np.floor(np.log2(tokens / 4096) * 2), 0, 7),
                    [str(i) for i in range(8)],
                ),
                ("sigma", np.minimum((sigma * 10).astype(int), 9), [str(i) for i in range(10)]),
                ("hff", np.minimum((hff * 5).astype(int), 4), [str(i) for i in range(5)]),
                (
                    "aspect",
                    np.digitize(width / height, [0.5, 0.75, 0.95, 1.05, 1.333, 2]),
                    [
                        "tall",
                        "portrait",
                        "near_portrait",
                        "square",
                        "near_landscape",
                        "landscape",
                        "wide",
                    ],
                ),
            ]
            for name, labels, names in axes:
                for i, label in enumerate(names):
                    selected = labels == i
                    scalars[f"share_{name}/{label}"] = selected.mean()
                    if selected.any():
                        scalars[f"loss_{name}/{label}"] = np.average(
                            loss[selected], weights=tokens[selected]
                        )
                        if name == "source":
                            scalars[f"alpha_loss/{label}"] = np.average(
                                opacity[selected], weights=tokens[selected]
                            )
                            scalars[f"token_share/{label}"] = tokens[selected].sum() / amount
            producer = read_json(self.data.producer_statistics)
            for name in ("pairs_s", "tokens_s", "cache_gib", "peak_gib", "total_pairs", "shapes"):
                if name in producer:
                    scalars[f"producer/{name}"] = producer[name]
            scalars["producer/windows_ahead"] = max(0, producer.get("window", 1) - clock.window)
            scalars["storage/pending_uploads"] = len(
                list((self.paths.checkpoints / "upload").glob("*.pt"))
            )
            scalars["storage/verified_uploads"] = len(
                list((self.paths.root / "uploads").glob("*.json"))
            )
            scalars["storage/pending_checks"] = len(list((self.paths.root / "jobs").glob("*.json")))
            services = read_json(self.paths.root / "services.json")
            for name, count in services.get("restarts", {}).items():
                scalars[f"restarts/{name}"] = count
            for key, value in scalars.items():
                self.writer.add_scalar(key, float(value), clock.step)
            if clock.step <= 5 or clock.step // 500 > self.first_step // 500:
                for key, batch in [
                    ("area_mp", tokens * 64 / 1e6),
                    ("width_over_height", width / height),
                    ("hff", hff),
                    ("loss", loss),
                    ("sigma", sigma),
                    ("gradient", gradients),
                ]:
                    self.writer.add_histogram("distribution/" + key, batch, clock.step, bins=32)
            self.writer.flush()
            record = dict(**asdict(clock), **{k: float(v) for k, v in scalars.items()})
            with (self.paths.logs / "metrics.jsonl").open("a") as file:
                file.write(json.dumps(record, allow_nan=False) + "\n")
            status(
                self.paths,
                clock,
                "training",
                rate=rate,
                accumulation=accumulation,
                batch=self.world * accumulation,
                loss=scalars["train/loss"].item(),
                tokens_s=amount / elapsed,
                peak_gib=float(stats[:, 1].max()),
            )
            print(
                f"trainer step {clock.step} hour {clock.seconds / 3600:.5f} global {amount / elapsed:.0f} tokens/s per GPU {amount / elapsed / self.world:.0f} "
                f"batch {accumulation * self.world} loss {scalars['train/loss']:.5f} grad {gradients.mean():.4f} lr {rate:.7g} "
                f"peak {stats[:, 1].max():.2f} GiB wait {scalars['speed/loader_ms']:.2f} ms imbalance {scalars['speed/rank_area_imbalance']:.3f}",
                flush=True,
            )
        self.frames.clear()
        self.attributes.clear()
        self.norms.clear()
        self.first_step = clock.step
        self.since = clock.seconds
        self.host = 0.0
        torch.cuda.reset_peak_memory_stats()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
