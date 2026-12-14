"""Static CUDA graphs for a small finite set of synchronized DDP shapes."""

import faulthandler
import os
import signal
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as distributed
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import MODELS_DIRECTORY
from stdev.pipelines.vae.batches import BUCKETS, ColorBatches
from stdev.pipelines.vae.loss import distance_vgg
from stdev.pipelines.vae.model import LocalKVAE, frozen_encoder
from stdev.training.ema import ModelEMA

Batch = tuple[torch.Tensor, ...]
Objective = Callable[[nn.Module, Batch], torch.Tensor]


def rank() -> int:
    return distributed.get_rank() if distributed.is_initialized() else 0


def world() -> int:
    return distributed.get_world_size() if distributed.is_initialized() else 1


def initialize() -> None:
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        distributed.init_process_group(
            "nccl",
            timeout=timedelta(minutes=20),
            device_id=torch.device("cuda", torch.cuda.current_device()),
        )
    torch.manual_seed(0)
    if "TORCH_LOGS" not in os.environ:
        torch._logging.set_logs(recompiles=True)


def aggregate(
    values: torch.Tensor, op: distributed.ReduceOp = distributed.ReduceOp.SUM
) -> torch.Tensor:
    """All-reduce CUDA [N] metrics in place and return the shared values."""
    if world() > 1:
        distributed.all_reduce(values, op=op)
    return values


def clock(seconds: float) -> float:
    return aggregate(
        torch.tensor(seconds, dtype=torch.float64, device="cuda"), distributed.ReduceOp.MAX
    ).item()


class Steps:
    def __init__(self, step: int) -> None:
        self.step = step

    def __iter__(self) -> Iterator[int]:
        current = self.step
        while True:
            yield current
            current += 1


def stream(dataset: Dataset, step: int, workers: int = 2) -> Iterator:
    return iter(
        DataLoader(
            dataset,
            sampler=Steps(step),
            batch_size=None,
            pin_memory=True,
            num_workers=workers,
            multiprocessing_context="fork",
            prefetch_factor=4,
        )
    )


@dataclass
class Stage:
    model: nn.Module
    objective: Objective
    examples: list[Batch]
    loader: Iterator
    tags: tuple[str, ...]
    sources: tuple[str, ...]
    rate: float
    warmup: int
    config: dict
    score_key: str = "patch_fid"


def rgb_stage(data_run: str, step: int, tiny: bool) -> Stage:
    from stdev.pipelines.vae.batches import RGB_SOURCES

    loader = stream(ColorBatches(data_run, rank()), step)
    model = LocalKVAE(pretrained=not tiny, tiny=tiny)
    teacher = frozen_encoder(tiny=tiny).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    perceptual = (
        None
        if tiny
        else _LPIPS(net="vgg")
        .requires_grad_(False)
        .eval()
        .to(device="cuda", memory_format=torch.channels_last)
    )

    def loss(network: nn.Module, inputs: Batch) -> torch.Tensor:
        """[B,H,W,3] RGB bytes to scalar loss, pixel, perceptual, KL, code RMS and alignment."""
        image = inputs[0].permute(0, 3, 1, 2).float().div(127.5).sub(1)
        result, mean, log_variance = network(image)
        kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
        pixel = (result - image).abs().mean()
        distance = (
            distance_vgg(perceptual, result, image)
            if perceptual is not None
            else torch.zeros_like(pixel)
        )
        with torch.no_grad():
            anchor = teacher(image.bfloat16()).float().chunk(2, dim=1)[0]
        alignment = (mean - anchor).square().mean()
        total = pixel + 0.25 * distance + 1e-4 * kl + 0.02 * alignment
        return torch.stack((total, pixel, distance, kl, mean.square().mean().sqrt(), alignment))

    examples = [
        (torch.randint(256, (batch, height, width, 3), device="cuda", dtype=torch.uint8),)
        for batch, height, width in BUCKETS
    ]
    return Stage(
        model,
        loss,
        examples,
        loader,
        ("loss", "l1", "perceptual", "kl", "rms", "alignment", "norm"),
        RGB_SOURCES,
        5e-6,
        160,
        dict(stage="rgb", tiny=tiny, buckets=BUCKETS, data_run=data_run),
    )


class Engine:
    """Capture the full optimizer update once per bucket, with non-overlapping replays."""

    def __init__(self, stage: Stage) -> None:
        self.stage = stage
        model = stage.model.to(device="cuda", memory_format=torch.channels_last)
        self.network = (
            DistributedDataParallel(
                model,
                device_ids=[torch.cuda.current_device()],
                forward_sync_buffers=False,
                static_graph=True,
                gradient_as_bucket_view=True,
            )
            if world() > 1
            else model
        )
        if world() > 1 and os.getenv("VAE_BF16_REDUCE", "1") == "1":
            self.network.register_comm_hook(None, default_hooks.bf16_compress_hook)
            stage.config["gradient_reduction"] = "bfloat16"
        self.ema = ModelEMA(model, decay=0.999, warmup_updates=0) if rank() == 0 else None
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.rate,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            capturable=True,
            fused=True,
        )
        self.graphs: list[torch.cuda.CUDAGraph] = []
        self.metrics: list[torch.Tensor] = []
        self.totals = torch.zeros(len(stage.tags), device="cuda")
        self.counts = torch.zeros(len(stage.sources), dtype=torch.long, device="cuda")
        self.bucket_counts = [0] * len(stage.examples)
        self.pixels = 0
        self.host = 0.0
        self.iterations = 0
        self.capture()

    def update(self, inputs: Batch) -> torch.Tensor:
        """Static CUDA batch to detached [M] loss terms including the pre-clip gradient norm."""
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            metrics = self.stage.objective(self.network, inputs)
        metrics[0].backward()
        norm = nn.utils.clip_grad_norm_(self.stage.model.parameters(), 1.0)
        self.optimizer.step()
        if self.ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(self.ema.ema_params, self.ema.model_params, 1 - self.ema.decay)
        return torch.cat((metrics.detach(), norm.view(1)))

    def capture(self) -> None:
        start = time.monotonic()
        torch.manual_seed(3000 + rank())
        for _ in range(12 if world() > 1 else 4):
            self.update(self.stage.examples[0])
        pool = torch.cuda.graph_pool_handle()
        for index, batch in enumerate(self.stage.examples):
            self.update(batch)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream()):
                metrics = self.update(batch)
            graph.replay()
            self.graphs.append(graph)
            self.metrics.append(metrics)
            if not torch.isfinite(metrics).all():
                raise FloatingPointError(f"capture failed on {index}: {metrics.tolist()}")
            if rank() == 0:
                print(
                    "captured",
                    index,
                    [tuple(t.shape) for t in batch],
                    "peak GiB",
                    round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                    flush=True,
                )
        for state in self.optimizer.state.values():
            for value in state.values():
                value.zero_()
        torch.cuda.synchronize()
        if rank() == 0:
            print("capture seconds", round(time.monotonic() - start, 2), flush=True)

    def step(self) -> int:
        start = time.monotonic()
        bucket, *tensors, counts = next(self.stage.loader)
        for target, source in zip(self.stage.examples[bucket], tensors, strict=True):
            target.copy_(source, non_blocking=True)
        self.counts.add_(counts.to("cuda", non_blocking=True))
        self.host += time.monotonic() - start
        self.graphs[bucket].replay()
        self.totals.add_(self.metrics[bucket])
        self.bucket_counts[bucket] += 1
        self.iterations += 1
        self.pixels += (
            self.stage.examples[bucket][0].numel() // self.stage.examples[bucket][0].shape[-1]
        )
        return bucket

    def statistics(self, seconds: float) -> dict[str, float]:
        values = aggregate(self.totals) / (world() * self.iterations)
        if not torch.isfinite(values).all():
            raise FloatingPointError(values.tolist())
        result = dict(zip(self.stage.tags, values.tolist(), strict=True))
        counts = aggregate(self.counts).tolist()
        result.update(
            {f"data/{name}": count for name, count in zip(self.stage.sources, counts, strict=True)}
        )
        result.update({f"bucket/{i}": count for i, count in enumerate(self.bucket_counts)})
        result.update(
            steps_per_second=self.iterations / seconds,
            samples_per_second=sum(counts) / seconds,
            tokens_per_gpu=self.pixels / 64 / seconds,
            tokens_per_second=self.pixels * world() / 64 / seconds,
            host_ms=self.host * 1000 / self.iterations,
            peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
        )
        self.totals.zero_()
        self.counts.zero_()
        self.bucket_counts = [0] * len(self.stage.examples)
        self.pixels = self.iterations = 0
        self.host = 0.0
        return result

    def close(self) -> None:
        """Release graph references to NCCL communicators before process group shutdown."""
        torch.cuda.synchronize()
        for graph in self.graphs:
            graph.reset()
        self.graphs.clear()
        if world() > 1:
            distributed.barrier()
