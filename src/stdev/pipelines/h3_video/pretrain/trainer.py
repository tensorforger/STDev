"""
DDP trainer of the H3 video upscaler pretraining. Every micro-step all ranks train on the same token class (drawn from
a step seeded generator by micro_step_probabilities); a rank's micro-batch is one shape (from one shard) with at most
MICRO_BATCH_TOKENS target tokens, so micro-steps take similar time on all ranks. Fixed schedule in training time
(synchronized across ranks): LR warmup over WARMUP_TOKENS, gradient accumulation ramp by ACCUMULATION_SCHEDULE (time
fractions, LR held), linear decay to zero over the last DECAY_FRACTION (a `control/decay` file with a length in hours
starts it earlier). AR8 random crop + replicate padding of the source (PAD_PROBABILITY per sample, loss only on valid
target tokens), hff with HFF_DROPOUT_PROBABILITY dropout to the learned null. `control/stop` (or SIGTERM) saves a
checkpoint and exits; a restart resumes from the latest checkpoint. Rank 0 keeps an EMA, writes snapshots (raw + EMA)
for the visual benchmark watcher, checkpoints, and uploads to R2.

Usage: CUDA_VISIBLE_DEVICES=0,1,2,3,4 torchrun --nproc-per-node 5 -m stdev.pipelines.h3_video.pretrain.trainer
           --run-name NAME --data-run-name DATA [--model-size s259m] [--learning-rate LR] [--training-hours H]
           [--max-steps N] [--no-upload] [--snapshot-interval-seconds S] [--cache-snapshot-before EPOCH_SECONDS]
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NCCL_CUMEM_HOST_ENABLE", "0")

import argparse
import faulthandler
import json
import random
import signal
import threading
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as distributed
from safetensors.torch import save_file
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch.utils.tensorboard import SummaryWriter

from stdev.data.shard_cache import cache_size_bytes, list_shards, read_shard_tensors
from stdev.pipelines.h3_video.model import (
    LATENT_CHANNELS,
    UPSCALE_MODES,
    H3VideoUpscalerTransformer,
    shift_sigmas,
    source_latent_frames_for,
    upscale_mode_index,
)
from stdev.pipelines.h3_video.pretrain.config import (
    ACCUMULATION_SCHEDULE,
    ADAM_BETAS,
    CHECKPOINT_INTERVAL_SECONDS,
    CONTROL_CHECK_INTERVAL_STEPS,
    DATA_WORKERS_PER_CLASS,
    DECAY_FRACTION,
    DEFAULT_MODEL_SIZE,
    DYNAMO_CACHE_SIZE_LIMIT,
    EMA_DECAY,
    GRADIENT_CLIP_NORM,
    HFF_DROPOUT_PROBABILITY,
    KEPT_CHECKPOINTS,
    KEPT_UPLOADS,
    LEARNING_RATES,
    LENGTH_MODES,
    LENGTH_SAMPLE_SHARES,
    LOG_INTERVAL_STEPS,
    MICRO_BATCH_TOKENS,
    MODEL_SIZES,
    PAD_MAX,
    PAD_PROBABILITY,
    RESIDUAL_MEAN,
    RESIDUAL_STD,
    SEED,
    SNAPSHOT_INTERVAL_SECONDS,
    SOURCE_VARIANTS,
    TOKEN_CLASSES,
    TRAINING_HOURS,
    TRAINING_SIGMA_SHIFT,
    UPLOAD_BUCKET,
    UPLOAD_INTERVAL_SECONDS,
    WARMUP_TOKENS,
    WEIGHT_DECAY,
    TokenClass,
    checkpointed_blocks_for,
    forward_batch_size_for,
    micro_step_probabilities,
)
from stdev.storage.checkpoints import latest_checkpoint, start_checkpoint_upload
from stdev.training.run_paths import RunPaths, data_run_paths, training_run_paths

TRAINING_DTYPE = torch.bfloat16
SIGMA_BIN_EDGES = (0.25, 0.5, 0.75)
EMPTY_CACHE_SLEEP_SECONDS = 5.0
SHARD_KEYS = ("latents_source", "latents_target", "hff", "variant_index")
GRADIENT_GROUPS = (
    "conditioning",
    "input_conv",
    "source_encoder",
    "blocks_early",
    "blocks_middle",
    "blocks_late",
    "output",
    "other",
)


class TrainingState:
    """
    Resumable counters. The schedule is a function of the training time as synchronized across ranks at the last
    control check (schedule_seconds), so all ranks agree on accumulation, LR and the end.
    """

    def __init__(self) -> None:
        self.step = 0
        self.tokens_seen = 0.0
        self.samples_seen = 0
        self.training_seconds = 0.0
        self.next_snapshot_seconds = SNAPSHOT_INTERVAL_SECONDS
        self.next_checkpoint_seconds = CHECKPOINT_INTERVAL_SECONDS
        self.next_upload_seconds = UPLOAD_INTERVAL_SECONDS
        self.ema_updates = 0
        self.decay_start_seconds = -1.0
        self.decay_seconds = 0.0

    def accumulation_factor(self, schedule_seconds: float, total_seconds: float) -> int:
        fraction = schedule_seconds / total_seconds
        return [factor for start, factor in ACCUMULATION_SCHEDULE if fraction >= start][-1]

    def learning_rate(self, base_learning_rate: float, schedule_seconds: float, warmup_tokens: int = WARMUP_TOKENS) -> float:
        warmup_factor = min(1.0, max(self.tokens_seen, 1.0) / warmup_tokens)
        decay_factor = 1.0
        if self.decay_start_seconds >= 0:
            decay_factor = max(0.0, 1.0 - (schedule_seconds - self.decay_start_seconds) / max(self.decay_seconds, 1.0))
        return base_learning_rate * warmup_factor * decay_factor

    def is_finished(self, schedule_seconds: float, total_seconds: float) -> bool:
        if schedule_seconds >= total_seconds:
            return True
        return self.decay_start_seconds >= 0 and schedule_seconds >= self.decay_start_seconds + self.decay_seconds

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    def load_dict(self, values: dict) -> None:
        self.__dict__.update(values)


class MicroBatchDataset(IterableDataset):
    """
    Endless micro-batches of one token class: a random shard (all samples of one shape) is read, shuffled and cut into
    micro-batches of MICRO_BATCH_TOKENS // tokens samples. `cache_before_ns` limits the shards to those written
    before that time (frozen cache for comparisons).
    """

    def __init__(self, directory: Path, seed: str, cache_before_ns: int) -> None:
        self.directory = directory
        self.seed = seed
        self.cache_before_ns = cache_before_ns

    def _shards(self) -> list[Path]:
        shards = list_shards(self.directory)
        if self.cache_before_ns > 0:
            shards = [path for path in shards if int(path.name.split("_")[0]) < self.cache_before_ns]
        return shards

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        generator = random.Random(f"{self.seed}-{worker_id}-{time.time_ns()}")
        while True:
            shards = self._shards()
            if not shards:
                time.sleep(EMPTY_CACHE_SLEEP_SECONDS)
                continue
            try:
                tensors = read_shard_tensors(generator.choice(shards), SHARD_KEYS)
            except (FileNotFoundError, OSError, KeyError, RuntimeError):
                continue
            count = tensors["hff"].shape[0]
            tokens = tensors["latents_target"][0].shape[1:].numel()
            micro_batch_size = max(1, MICRO_BATCH_TOKENS // tokens)
            order = torch.randperm(count, generator=torch.Generator().manual_seed(generator.getrandbits(32)))
            for start in range(0, count, micro_batch_size):
                indices = order[start : start + micro_batch_size]
                yield {name: tensor[indices] for name, tensor in tensors.items()}


def make_data_loaders(data_paths: RunPaths, rank: int, cache_before_ns: int) -> dict[str, DataLoader]:
    return {
        token_class.name: DataLoader(
            MicroBatchDataset(data_paths.cache / token_class.name, f"{SEED}-{rank}-{token_class.name}", cache_before_ns),
            batch_size=None,
            num_workers=DATA_WORKERS_PER_CLASS,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )
        for token_class in TOKEN_CLASSES
    }


def sample_training_sigmas(batch_size: int, device: torch.device) -> torch.Tensor:
    """
    returns:
        sigmas: [B], values: [0...1], logit-normal distributed and shifted
    """
    return shift_sigmas(torch.sigmoid(torch.randn(batch_size, device=device)), TRAINING_SIGMA_SHIFT)


def choose_token_class(step: int, micro_step: int) -> TokenClass:
    """
    Token class of a micro-step, the same on all ranks.
    """
    probabilities = micro_step_probabilities()
    generator = random.Random(f"{SEED}-{step}-{micro_step}")
    return generator.choices(TOKEN_CLASSES, weights=[probabilities[token_class.name] for token_class in TOKEN_CLASSES])[0]


def crop_and_pad(latents_source: torch.Tensor, scale: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """
    AR8 training augmentation: with PAD_PROBABILITY per sample keep the top-left (h - p_h) x (w - p_w) source tokens
    (p in 0...PAD_MAX per axis, not both 0, smaller than the side) and replicate-pad back to h x w (the inference
    padding), so the model sees padded borders. Shapes are unchanged.

    args:
        latents_source: [B, C, T, h, w]
        scale: target / source size (2 for spatial modes, 1 for the temporal mode)
    returns:
        latents_source: [B, C, T, h, w], valid: [B, s h, s w] bool (False = target tokens that come from padding)
    """
    batch_size, _, _, height, width = latents_source.shape
    device = latents_source.device
    valid = torch.ones(batch_size, scale * height, scale * width, dtype=torch.bool, device=device)
    latents_source = latents_source.clone()
    for index in range(batch_size):
        if random.random() >= PAD_PROBABILITY:
            continue
        pad_height, pad_width = 0, 0
        while pad_height == 0 and pad_width == 0:
            pad_height = random.randint(0, min(PAD_MAX, height - 1))
            pad_width = random.randint(0, min(PAD_MAX, width - 1))
        rows = torch.arange(height, device=device).clamp(max=height - 1 - pad_height)
        columns = torch.arange(width, device=device).clamp(max=width - 1 - pad_width)
        latents_source[index] = latents_source[index][:, :, rows][:, :, :, columns]
        valid[index, scale * (height - pad_height) :] = False
        valid[index, :, scale * (width - pad_width) :] = False
    return latents_source, valid


def gradient_group(name: str, depth: int) -> str:
    if name.startswith("blocks."):
        index = int(name.split(".")[1])
        return ("blocks_early", "blocks_middle", "blocks_late")[min(2, 3 * index // depth)]
    if name.startswith(("output", "output_modulation", "output_norm")):
        return "output"
    group = name.split(".")[0]
    return group if group in GRADIENT_GROUPS else "other"


def read_decay_hours(paths: RunPaths) -> float:
    """
    Decay length in hours from `control/decay`, 0 when the file does not exist; an empty or unreadable file means
    DECAY_FRACTION of the training time so far (signalled as -1).
    """
    if not paths.decay_request.exists():
        return 0.0
    try:
        hours = float(paths.decay_request.read_text().strip())
    except ValueError:
        return -1.0
    return hours if hours > 0 else -1.0


def save_checkpoint(
    paths: RunPaths,
    model: H3VideoUpscalerTransformer,
    optimizer: torch.optim.Optimizer,
    ema_parameters: list[torch.Tensor],
    state: TrainingState,
    model_size: str,
) -> Path:
    """
    Full resumable checkpoint; keeps the newest KEPT_CHECKPOINTS.
    """
    path = paths.checkpoints / f"checkpoint_{state.step:09d}.pt"
    temporary_path = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "ema": [parameter.cpu() for parameter in ema_parameters],
            "optimizer": optimizer.state_dict(),
            "state": state.to_dict(),
            "model_size": model_size,
            "model_config": model.config.to_dict(),
            "architecture": type(model).__name__,
        },
        temporary_path,
    )
    temporary_path.replace(path)
    for old_path in sorted(paths.checkpoints.glob("checkpoint_*.pt"))[:-KEPT_CHECKPOINTS]:
        old_path.unlink()
    print(f"trainer: checkpoint {path.name}", flush=True)
    return path


def save_snapshot(
    paths: RunPaths,
    model: H3VideoUpscalerTransformer,
    ema_parameters: list[torch.Tensor],
    state: TrainingState,
    tag: str,
    model_size: str,
) -> None:
    """
    Raw and EMA weights in bf16 and the buffers (residual statistics) in float32 under `buffers.`, with a json sidecar
    (step, tokens, time, model size and config) for the benchmark watcher.
    """
    tensors: dict[str, torch.Tensor] = {}
    for (name, parameter), ema_parameter in zip(model.named_parameters(), ema_parameters):
        tensors[f"raw.{name}"] = parameter.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"ema.{name}"] = ema_parameter.to(torch.bfloat16).cpu().contiguous()
    for name, buffer in model.named_buffers():
        if name in model.state_dict():
            tensors[f"buffers.{name}"] = buffer.detach().float().cpu().contiguous()
    stem = f"{tag}_{state.step:09d}"
    temporary_path = paths.snapshots / f".{stem}.tmp"
    save_file(tensors, str(temporary_path))
    metadata = {
        "step": state.step,
        "tokens_seen": state.tokens_seen,
        "samples_seen": state.samples_seen,
        "training_seconds": state.training_seconds,
        "tag": tag,
        "architecture": type(model).__name__,
        "model_size": model_size,
        "model_config": model.config.to_dict(),
    }
    (paths.snapshots / f"{stem}.json").write_text(json.dumps(metadata))
    temporary_path.replace(paths.snapshots / f"{stem}.safetensors")
    print(f"trainer: snapshot {stem}", flush=True)


def read_producer_statistics(data_paths: RunPaths) -> dict:
    try:
        return json.loads(data_paths.producer_statistics.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def warm_compile(
    model: H3VideoUpscalerTransformer,
    distributed_model: DistributedDataParallel,
    device: torch.device,
    checkpoint_settings: list[int],
) -> None:
    """
    Compiles forward and backward of the shape-agnostic blocks before the clock starts (no gradient sync): both frame
    counts and two non-square sizes at every gradient checkpointing setting in use.
    """
    # Per frame count (num_frames is static in the 3D attention block): batch 1 (specialized) and batch > 1 (dynamic
    # batch x frames), plus the smallest 16 x 16 size, all <= 17k tokens (no checkpointing). A missing combination recompiles mid-training (~2-4 min, all
    # ranks wait).
    cases = [
        (1, 12, 24, 40), (2, 12, 32, 16), (3, 12, 16, 16),
        (1, 22, 16, 24), (2, 22, 24, 16), (2, 22, 16, 16),
    ]  # fmt: skip
    for checkpointed_blocks in checkpoint_settings:
        model.checkpointed_blocks = checkpointed_blocks
        for batch_size, frames, height, width in cases:
            source_frames = source_latent_frames_for(frames)
            with distributed_model.no_sync():
                with torch.autocast("cuda", dtype=TRAINING_DTYPE):
                    velocity = distributed_model(
                        torch.randn(batch_size, LATENT_CHANNELS, frames, height, width, device=device),
                        torch.rand(batch_size, device=device),
                        torch.randn(batch_size, LATENT_CHANNELS, source_frames, height // 2, width // 2, device=device),
                        torch.rand(batch_size, device=device),
                        torch.ones(batch_size, dtype=torch.bool, device=device),
                    )
                velocity.float().square().mean().backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-run-name", required=True)
    parser.add_argument("--model-size", default=DEFAULT_MODEL_SIZE, choices=sorted(MODEL_SIZES))
    parser.add_argument("--learning-rate", type=float, default=0.0, help="0: LEARNING_RATES of the model size")
    parser.add_argument("--warmup-tokens", type=int, default=WARMUP_TOKENS)
    parser.add_argument("--training-hours", type=float, default=TRAINING_HOURS)
    parser.add_argument("--decay-fraction", type=float, default=DECAY_FRACTION)
    parser.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps of this session")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--snapshot-interval-seconds", type=float, default=SNAPSHOT_INTERVAL_SECONDS)
    parser.add_argument(
        "--cache-snapshot-before", type=float, default=0.0, help="train only on shards written before this epoch time"
    )
    arguments = parser.parse_args()
    if arguments.warmup_tokens <= 0:
        parser.error("--warmup-tokens must be positive")
    total_seconds = arguments.training_hours * 3600.0
    decay_start_seconds = (1.0 - arguments.decay_fraction) * total_seconds
    learning_rate_peak = arguments.learning_rate or LEARNING_RATES[arguments.model_size]
    config = MODEL_SIZES[arguments.model_size]

    faulthandler.register(signal.SIGUSR1, all_threads=True)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    distributed.init_process_group("nccl", timeout=timedelta(minutes=20), device_id=device)
    rank = distributed.get_rank()
    world_size = distributed.get_world_size()
    is_main = rank == 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = DYNAMO_CACHE_SIZE_LIMIT
    torch._logging.set_logs(recompiles=True)  # every mid-training recompile stalls all ranks: log its guard failure

    paths = training_run_paths(arguments.run_name)
    data_paths = data_run_paths(arguments.data_run_name)
    if is_main:
        paths.create()
    distributed.barrier()
    # Data workers are forked before torch.compile starts its Python threads (compile worker pool): a fork while
    # another thread holds the import lock deadlocked a worker (`from torch.utils.data import ...`), hanging all ranks.
    cache_before_ns = int(arguments.cache_snapshot_before * 1e9)
    loaders = make_data_loaders(data_paths, rank, cache_before_ns)
    iterators = {name: iter(loader) for name, loader in loaders.items()}

    torch.manual_seed(SEED)
    model = H3VideoUpscalerTransformer(config, RESIDUAL_MEAN, RESIDUAL_STD).to(device)
    torch.manual_seed(SEED * 1000 + rank + int(time.time()) % 100000)
    random.seed(SEED * 1000 + rank + time.time_ns() % 100000)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate_peak, betas=ADAM_BETAS, weight_decay=WEIGHT_DECAY, fused=True
    )
    state = TrainingState()
    state.next_snapshot_seconds = arguments.snapshot_interval_seconds
    ema_parameters: list[torch.Tensor] = []
    checkpoint_path = latest_checkpoint(paths.checkpoints)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["model_size"] != arguments.model_size:
            raise SystemExit(f"trainer: checkpoint is {checkpoint['model_size']}, not {arguments.model_size}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        state.load_dict(checkpoint["state"])
        if is_main:
            ema_parameters = [parameter.to(device) for parameter in checkpoint["ema"]]
            print(f"trainer: resumed from {checkpoint_path.name} at step {state.step}", flush=True)
        del checkpoint
    if is_main and not ema_parameters:
        ema_parameters = [parameter.detach().float().clone() for parameter in model.parameters()]

    model.compile_blocks(dynamic=True)
    distributed_model = DistributedDataParallel(model, device_ids=[local_rank], gradient_as_bucket_view=True)
    distributed_model.register_comm_hook(None, default_hooks.bf16_compress_hook)
    parameters = list(model.parameters())
    parameter_names = [name for name, _ in model.named_parameters()]
    parameter_groups = [GRADIENT_GROUPS.index(gradient_group(name, config.depth)) for name in parameter_names]

    checkpoint_settings = sorted(
        {checkpointed_blocks_for(arguments.model_size, tokens, config.depth) for tokens in (1, 20_000, 45_000, 95_000)}
    )
    compile_start = time.perf_counter()
    warm_compile(model, distributed_model, device, checkpoint_settings)
    if is_main:
        parameter_count = sum(parameter.numel() for parameter in parameters)
        print(
            f"trainer: {arguments.model_size} {parameter_count / 1e6:.1f}M parameters, {world_size} ranks, compiled in "
            f"{time.perf_counter() - compile_start:.0f}s, lr {learning_rate_peak:.2e}, {arguments.training_hours} h "
            f"with decay from {decay_start_seconds / 3600:.2f} h, checkpointing settings {checkpoint_settings}",
            flush=True,
        )
    summary_writer = SummaryWriter(str(paths.tensorboard / "train")) if is_main else None
    if is_main:
        summary_writer.add_text(
            "config", json.dumps({**vars(arguments), "model": config.to_dict(), "length_shares": LENGTH_SAMPLE_SHARES}),
            state.step,
        )

    termination_requested = False

    def request_termination(signal_number: int, frame: object) -> None:
        nonlocal termination_requested
        termination_requested = True

    signal.signal(signal.SIGTERM, request_termination)

    class_names = [token_class.name for token_class in TOKEN_CLASSES]
    length_names = list(LENGTH_MODES)
    sigma_bins = len(SIGMA_BIN_EDGES) + 1
    class_offset = 0
    sigma_offset = class_offset + 2 * len(class_names)
    variant_offset = sigma_offset + 2 * sigma_bins
    length_offset = variant_offset + 2 * len(SOURCE_VARIANTS)
    mode_offset = length_offset + 2 * len(length_names)
    statistics = torch.zeros(mode_offset + 2 * len(UPSCALE_MODES), device=device)
    sigma_edges = torch.tensor(SIGMA_BIN_EDGES, device=device)
    gradient_norm_sum = torch.zeros((), device=device)
    gradient_norm_max = torch.zeros((), device=device)
    group_norm_sums = torch.zeros(len(GRADIENT_GROUPS), device=device)
    parameter_group_indices = torch.tensor(parameter_groups, device=device)
    interval_steps = 0
    interval_tokens = 0.0
    interval_samples = 0
    interval_start_time = time.perf_counter()
    step_start_time = time.perf_counter()
    upload_thread: threading.Thread | None = None
    steps_this_session = 0
    torch.cuda.reset_peak_memory_stats()
    schedule_seconds = state.training_seconds
    is_finished = False

    def add_grouped(offset: int, count: int, indices: torch.Tensor, values: torch.Tensor) -> None:
        statistics[offset : offset + count] += torch.zeros(count, device=device).index_add_(0, indices, values)
        statistics[offset + count : offset + 2 * count] += torch.bincount(indices, minlength=count).float()

    while True:
        accumulation = state.accumulation_factor(schedule_seconds, total_seconds)
        learning_rate = state.learning_rate(learning_rate_peak, schedule_seconds, arguments.warmup_tokens)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        micro_batches = []
        for micro_step in range(accumulation):
            token_class = choose_token_class(state.step, micro_step)
            micro_batches.append((token_class, next(iterators[token_class.name])))
        local_counts = [
            (batch["latents_target"][:, 0].numel(), batch["latents_target"].shape[0]) for _, batch in micro_batches
        ]
        step_counts = torch.tensor(
            [sum(tokens for tokens, _ in local_counts), sum(samples for _, samples in local_counts)],
            device=device,
            dtype=torch.float64,
        )
        distributed.all_reduce(step_counts)
        global_tokens = step_counts[0].item()
        step_samples = int(step_counts[1].item())
        for micro_step, ((token_class, batch), (micro_tokens, _)) in enumerate(zip(micro_batches, local_counts)):
            latents_source = batch["latents_source"].to(device, non_blocking=True)
            latents_target = batch["latents_target"].to(device, non_blocking=True)
            hff = batch["hff"].to(device, non_blocking=True)
            variant_index = batch["variant_index"].to(device, non_blocking=True).long()
            batch_size, _, num_frames = latents_target.shape[:3]
            scale = latents_target.shape[-1] // latents_source.shape[-1]
            mode_index = upscale_mode_index(tuple(latents_source.shape), tuple(latents_target.shape))
            latents_source, valid = crop_and_pad(latents_source, scale)
            weight = valid[:, None, None].float()  # [B, 1, 1, H, W]
            residual = model.to_residual(latents_target, latents_source) * weight
            noise = torch.randn_like(residual)
            sigmas = sample_training_sigmas(batch_size, device)
            blend = sigmas[:, None, None, None, None]
            noisy_residual = (1.0 - blend) * residual + blend * noise
            hff_mask = torch.rand(batch_size, device=device) >= HFF_DROPOUT_PROBABILITY
            forward_batch_size = forward_batch_size_for(arguments.model_size, batch_size, micro_tokens, world_size)
            forward_tokens = forward_batch_size * (micro_tokens // batch_size)
            model.checkpointed_blocks = checkpointed_blocks_for(arguments.model_size, forward_tokens, config.depth)
            is_last_micro_step = micro_step == accumulation - 1
            synchronize_gradients = is_last_micro_step and world_size > 1
            target_velocity = noise - residual
            losses = []
            with nullcontext() if synchronize_gradients else distributed_model.no_sync():
                for start in range(0, batch_size, forward_batch_size):
                    part = slice(start, start + forward_batch_size)
                    with torch.autocast("cuda", dtype=TRAINING_DTYPE):
                        velocity = distributed_model(
                            noisy_residual[part], sigmas[part], latents_source[part], hff[part], hff_mask[part]
                        )
                    squared_error = (velocity.float() - target_velocity[part]).square() * weight[part]
                    sample_losses = squared_error.sum(dim=(1, 2, 3, 4)) / (
                        weight[part].sum(dim=(1, 2, 3, 4)) * LATENT_CHANNELS * num_frames
                    )
                    (sample_losses.mean() * (forward_tokens * world_size / global_tokens)).backward()
                    losses.append(sample_losses.detach())
            detached_losses = losses[0] if len(losses) == 1 else torch.cat(losses)
            class_index = class_names.index(token_class.name)
            statistics[class_offset + 2 * class_index] += detached_losses.mean()
            statistics[class_offset + 2 * class_index + 1] += 1
            add_grouped(sigma_offset, sigma_bins, torch.bucketize(sigmas, sigma_edges), detached_losses)
            add_grouped(variant_offset, len(SOURCE_VARIANTS), variant_index, detached_losses)
            length_index = torch.full((batch_size,), int(num_frames > 12), device=device)
            add_grouped(length_offset, len(length_names), length_index, detached_losses)
            mode_indices = torch.full((batch_size,), mode_index, device=device)
            add_grouped(mode_offset, len(UPSCALE_MODES), mode_indices, detached_losses)

        is_log_step = (state.step + 1) % LOG_INTERVAL_STEPS == 0
        if is_log_step and is_main:
            gradient_norms = torch.stack(torch._foreach_norm([parameter.grad for parameter in parameters]))
            group_norm_sums.zero_().index_add_(0, parameter_group_indices, gradient_norms.square())
            group_norm_sums.sqrt_()
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CLIP_NORM)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        gradient_norm_sum += gradient_norm.detach()
        gradient_norm_max = torch.maximum(gradient_norm_max, gradient_norm.detach())

        if is_main:
            state.ema_updates += 1
            decay = min(EMA_DECAY, (1.0 + state.ema_updates) / (10.0 + state.ema_updates))
            torch._foreach_lerp_(ema_parameters, [parameter.detach() for parameter in parameters], 1.0 - decay)

        now = time.perf_counter()
        if steps_this_session > 0:
            state.training_seconds += now - step_start_time
        else:
            interval_start_time = now
        step_start_time = now
        state.step += 1
        state.tokens_seen += global_tokens
        state.samples_seen += step_samples
        steps_this_session += 1
        if steps_this_session > 1:
            interval_steps += 1
            interval_tokens += global_tokens
            interval_samples += step_samples

        if state.step % CONTROL_CHECK_INTERVAL_STEPS == 0 or termination_requested:
            control = torch.zeros(3, device=device)
            if is_main:
                control[0] = float(paths.stop_request.exists())
                control[1] = state.training_seconds
                if state.decay_start_seconds < 0:
                    control[2] = read_decay_hours(paths)
                    if control[2] == 0 and state.training_seconds >= decay_start_seconds:
                        control[2] = (total_seconds - decay_start_seconds) / 3600.0
            control[0] += float(termination_requested)
            distributed.all_reduce(control, op=distributed.ReduceOp.MAX)
            state.training_seconds = control[1].item()
            schedule_seconds = state.training_seconds
            decay_hours = control[2].item()
            if state.decay_start_seconds < 0 and decay_hours != 0:
                state.decay_start_seconds = schedule_seconds
                state.decay_seconds = (
                    decay_hours * 3600.0 if decay_hours > 0 else arguments.decay_fraction * schedule_seconds
                )
                if is_main:
                    if paths.decay_request.exists():
                        paths.decay_request.rename(paths.control / "decay.accepted")
                    print(
                        f"trainer: LR decay started at {schedule_seconds / 3600:.2f} h, step {state.step}, "
                        f"over {state.decay_seconds / 3600:.2f} h",
                        flush=True,
                    )
            is_finished = state.is_finished(schedule_seconds, total_seconds)
            if control[0] > 0:
                if is_main:
                    save_checkpoint(paths, model, optimizer, ema_parameters, state, arguments.model_size)
                    paths.stop_request.unlink(missing_ok=True)
                    print("trainer: stopped on request", flush=True)
                break

        if is_log_step:
            distributed.all_reduce(statistics)
            if is_main:
                elapsed = time.perf_counter() - interval_start_time

                def grouped_means(offset: int, names: list[str] | tuple[str, ...]) -> dict[str, float]:
                    values = statistics[offset : offset + 2 * len(names)].tolist()
                    sums, counts = values[: len(names)], values[len(names) :]
                    return {name: total / count for name, total, count in zip(names, sums, counts) if count > 0}

                class_losses = statistics[class_offset : class_offset + 2 * len(class_names)].view(-1, 2).tolist()
                total_loss = sum(loss_sum for loss_sum, _ in class_losses) / max(
                    1.0, sum(count for _, count in class_losses)
                )
                producer = read_producer_statistics(data_paths)
                produced_total = producer.get("produced_samples_total", 0)
                scalars = {
                    "train/loss": total_loss,
                    "train/learning_rate": learning_rate,
                    "train/accumulation": accumulation,
                    "train/global_batch_samples": step_samples,
                    "train/global_batch_tokens": global_tokens,
                    "train/tokens_seen": state.tokens_seen,
                    "train/samples_seen": state.samples_seen,
                    "train/tokens_per_second": interval_tokens / max(elapsed, 1e-6),
                    "train/tokens_per_second_per_gpu": interval_tokens / max(elapsed, 1e-6) / world_size,
                    "train/samples_per_second": interval_samples / max(elapsed, 1e-6),
                    "train/step_seconds": elapsed / max(interval_steps, 1),
                    "train/training_hours": state.training_seconds / 3600,
                    "train/decay_started": float(state.decay_start_seconds >= 0),
                    "train/grad_norm_mean": gradient_norm_sum.item() / LOG_INTERVAL_STEPS,
                    "train/grad_norm_max": gradient_norm_max.item(),
                    "train/weight_norm": torch.linalg.vector_norm(torch.stack(torch._foreach_norm(parameters))).item(),
                    "system/gpu_memory_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                    "data/produced_total": produced_total,
                    "data/producer_samples_per_second": producer.get("samples_per_second", 0.0),
                    "data/cache_gb": cache_size_bytes(data_paths.cache) / 2**30,
                }
                if produced_total > 0:
                    scalars["data/mean_reuse"] = state.samples_seen / produced_total
                for name, (loss_sum, count) in zip(class_names, class_losses):
                    if count > 0:
                        scalars[f"loss_by_class/{name}"] = loss_sum / count
                bin_names = [
                    f"{lower:.2f}_{upper:.2f}"
                    for lower, upper in zip((0.0,) + SIGMA_BIN_EDGES, SIGMA_BIN_EDGES + (1.0,))
                ]
                for name, value in grouped_means(sigma_offset, bin_names).items():
                    scalars[f"loss_by_sigma/{name}"] = value
                for name, value in grouped_means(variant_offset, SOURCE_VARIANTS).items():
                    scalars[f"loss_by_variant/{name}"] = value
                for name, value in grouped_means(length_offset, length_names).items():
                    scalars[f"loss_by_length/{name}"] = value
                for name, value in grouped_means(mode_offset, UPSCALE_MODES).items():
                    scalars[f"loss_by_mode/{name}"] = value
                for group_name, group_norm in zip(GRADIENT_GROUPS, group_norm_sums.tolist()):
                    scalars[f"grad_norm_by_group/{group_name}"] = group_norm
                for name, value in scalars.items():
                    summary_writer.add_scalar(name, value, state.step)
                print(
                    f"trainer: step {state.step} loss {total_loss:.4f} lr {learning_rate:.2e} acc {accumulation} "
                    f"grad {scalars['train/grad_norm_mean']:.3f}/{scalars['train/grad_norm_max']:.3f} "
                    f"{scalars['train/tokens_per_second'] / 1e3:.0f}k tokens/s "
                    f"({scalars['train/tokens_per_second'] / world_size / 1e3:.0f}k per GPU) "
                    f"{scalars['train/samples_per_second']:.1f} samples/s, "
                    f"mem {scalars['system/gpu_memory_peak_gb']:.1f} GB, {state.training_seconds / 3600:.2f} h",
                    flush=True,
                )
                torch.cuda.reset_peak_memory_stats()
            statistics.zero_()
            gradient_norm_sum.zero_()
            gradient_norm_max.zero_()
            interval_steps = 0
            interval_tokens = 0.0
            interval_samples = 0
            interval_start_time = time.perf_counter()

        is_smoke_finished = arguments.max_steps > 0 and steps_this_session >= arguments.max_steps
        if is_main and not is_finished and state.training_seconds >= state.next_snapshot_seconds:
            save_snapshot(paths, model, ema_parameters, state, "scheduled", arguments.model_size)
            state.next_snapshot_seconds = state.training_seconds + arguments.snapshot_interval_seconds
        if is_main and not is_finished and state.training_seconds >= state.next_checkpoint_seconds:
            checkpoint_path = save_checkpoint(paths, model, optimizer, ema_parameters, state, arguments.model_size)
            state.next_checkpoint_seconds = state.training_seconds + CHECKPOINT_INTERVAL_SECONDS
            if not arguments.no_upload and state.training_seconds >= state.next_upload_seconds:
                if upload_thread is None or not upload_thread.is_alive():
                    upload_thread = start_checkpoint_upload(
                        checkpoint_path, arguments.run_name, UPLOAD_BUCKET, KEPT_UPLOADS
                    )
                    state.next_upload_seconds = state.training_seconds + UPLOAD_INTERVAL_SECONDS

        if is_finished or is_smoke_finished:
            if is_main:
                checkpoint_path = save_checkpoint(paths, model, optimizer, ema_parameters, state, arguments.model_size)
                save_snapshot(paths, model, ema_parameters, state, "final", arguments.model_size)
                if is_finished:
                    paths.training_done.write_text(json.dumps(state.to_dict()))
                    if not arguments.no_upload:
                        if upload_thread is not None:
                            upload_thread.join()
                        upload_thread = start_checkpoint_upload(
                            checkpoint_path, arguments.run_name, UPLOAD_BUCKET, KEPT_UPLOADS
                        )
                print(f"trainer: finished at step {state.step}", flush=True)
            break

    if summary_writer is not None:
        summary_writer.close()
    if upload_thread is not None:
        upload_thread.join()
    distributed.barrier()
    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
