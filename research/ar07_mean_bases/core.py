"""
Autoresearch 7: mean prediction bases for latent translation (H3 -> FLUX.2) and latent upscaling (FLUX.2 512 -> 1024).

One code path for every run, so runs differ only in their `RunConfig`:
- task "translator": source = normalized H3-Image latents [B, 24, 64, 64], target = FLUX.2 latents [B, 32, 128, 128];
  task "upscaler": source = FLUX.2 latents of the bilinear 512 downscale [B, 32, 64, 64], same target.
- mode "mean": deterministic regression (MSE) of the target on top of the prior base (linear least squares map for
  the translator, bilinear upsampling for the upscaler); its predictions become a "learned base" for flow runs.
- mode "flow": rectified flow on the per channel normalized residual r = (target - base - mean) / std over a base
  ("linear", "bilinear" or a finished mean run, whose predictions on the training set are cached).

Architectures: "transformer" (Steppe-Flux.2 window transformer at the target grid, autoresearch_3 / 6 layout) and
"conv_mlp" (a 3x3 non-linear map on the source grid, the same receptive field as the linear base).
"""

import importlib.util
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import REPOSITORY_ROOT

DATASET_DIRECTORY = REPOSITORY_ROOT / "data" / "training" / "ar7_4klsdb_20k"
RUNS_DIRECTORY = Path(__file__).resolve().parent / "runs"
OUTPUTS_DIRECTORY = REPOSITORY_ROOT / "outputs" / "research" / "ar07_mean_bases"
BASES_DIRECTORY = OUTPUTS_DIRECTORY / "bases"
MODEL_FILE_NAME = "model.safetensors"

DEVICE = "cuda"
TARGET_CHANNELS = 32
TARGET_KEY = "latents_flux2"
SOURCE_KEYS = {"translator": "latents_h3", "upscaler": "latents_flux2_512"}
SOURCE_CHANNELS = {"translator": 24, "upscaler": 32}
PRIOR_BASES = {"translator": "linear", "upscaler": "bilinear"}
NUM_VALIDATION_SAMPLES = 256
FREQUENCY_DIM = 256
SIGMA_SCALE = 1000.0
MAX_NORM_GROUPS = 32
WINDOW_SIZE = 8
LOG_INTERVAL_STEPS = 100
SMOKE_STEPS = 3
NUM_WORKERS = 6
PREFETCH_FACTOR = 4
ADAM_BETAS = (0.9, 0.95)
GRADIENT_CLIP_NORM = 1.0
TRAINING_DTYPE = torch.bfloat16
INFERENCE_DTYPE = torch.bfloat16
TRAINING_COMPILE_MODE = "max-autotune-no-cudagraphs"


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    task: str
    mode: str
    base: str
    architecture: str = "transformer"
    width: int = 384
    depth: int = 12
    head_dim: int = 64
    source_encoder_width: int = 384
    source_encoder_blocks: int = 2
    condition_dim: int = 512
    conv_mlp_hidden: int = 512
    training_minutes: float = 30.0
    batch_size: int = 4
    learning_rate: float = 1.7e-3
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    decay_fraction: float = 0.5
    training_sigma_shift: float = 1.0
    compile_training: bool = True
    sampling_steps: int = 30
    sampling_shift: float = 2.0
    initial_noise_scale: float = 1.0
    seed: int = 0
    inference_seed: int = 0
    training_fold: int = -1
    weights_from: str = ""
    base_low_band_pool: int = 0
    low_band_noise_scale: float = 1.0


def load_run_config(run_name: str) -> RunConfig:
    path = RUNS_DIRECTORY / f"{run_name}.py"
    specification = importlib.util.spec_from_file_location(f"ar7_{run_name}", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    config = module.CONFIG
    if config.run_name != run_name:
        raise RuntimeError(f"{path} defines run_name {config.run_name!r}")
    return config


def run_directory(run_name: str) -> Path:
    return OUTPUTS_DIRECTORY / run_name / "checkpoints"


def is_learned_base(base: str) -> bool:
    return base.startswith("run_")


def inference_base_run(base: str) -> str:
    """
    A cross-fitted base "run_A+run_B" (mean runs trained on folds 0 / 1) runs model A at inference.
    """
    return base.split("+")[0]


# ---------------------------------------------------------------------------------------------------------------------
# Data


def valid_rows() -> np.ndarray:
    """
    returns:
        rows: [N_valid], indices of encoded samples, sorted
    """
    done = None
    for path in sorted(DATASET_DIRECTORY.glob("done_*.npy")):
        done = np.load(path) if done is None else done | np.load(path)
    return np.flatnonzero(done)


def split_rows() -> tuple[np.ndarray, np.ndarray]:
    """
    returns:
        training rows, validation rows (the last NUM_VALIDATION_SAMPLES valid rows, never trained on)
    """
    rows = valid_rows()
    return rows[:-NUM_VALIDATION_SAMPLES], rows[-NUM_VALIDATION_SAMPLES:]


def open_array(name: str) -> np.ndarray:
    return np.load(DATASET_DIRECTORY / f"{name}.npy", mmap_mode="r")


def base_cache_path(base: str) -> Path:
    return BASES_DIRECTORY / base / "cache.npy"


def base_statistics_path(base: str, task: str) -> Path:
    name = base if is_learned_base(base) else f"{base}_{task}"
    return BASES_DIRECTORY / name / "statistics.pt"


class LatentPairDataset(Dataset):
    """
    Infinite stream of (target, source[, cached base]) training samples, deterministic for an index.
    """

    def __init__(self, task: str, base: str, seed: int, rows: np.ndarray) -> None:
        self.source_key = SOURCE_KEYS[task]
        self.cached_base_path = base_cache_path(base) if is_learned_base(base) else None
        self.seed = seed
        self.rows = rows
        self.arrays: dict[str, np.ndarray] | None = None

    def __len__(self) -> int:
        return 1_000_000_000

    def _open(self) -> dict[str, np.ndarray]:
        if self.arrays is None:
            self.arrays = {"target": open_array(TARGET_KEY), "source": open_array(self.source_key)}
            if self.cached_base_path is not None:
                self.arrays["base"] = np.load(self.cached_base_path, mmap_mode="r")
        return self.arrays

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """
        returns:
            target: [32, 128, 128], source: [C, 64, 64], base (cached learned bases only): [32, 128, 128];
            dtype: torch.float16
        """
        arrays = self._open()
        row = int(self.rows[np.random.default_rng([self.seed, index]).integers(0, len(self.rows))])
        return {name: torch.from_numpy(np.array(array[row])) for name, array in arrays.items()}


def iterate_batches(data_loader: DataLoader) -> Iterator[dict[str, torch.Tensor]]:
    while True:
        yield from data_loader


# ---------------------------------------------------------------------------------------------------------------------
# Fixed bases


class LinearBase(nn.Module):
    """
    Least squares map from a 3x3 source token neighbourhood to the 2x2 target patch of the centre token
    (replicate padding, pixel shuffle). Fitted by `research/ar07_mean_bases/prepare_bases.py`.
    """

    def __init__(self, task: str) -> None:
        super().__init__()
        fit = torch.load(BASES_DIRECTORY / f"linear_{task}" / "fit.pt")
        kernel = fit["kernel"]
        weight = fit["weight"]  # [C * k * k + 1, 4 * 32], rows ordered (channel, ky, kx), bias last
        self.padding = kernel // 2
        source_channels = SOURCE_CHANNELS[task]
        self.register_buffer(
            "weight", weight[:-1].T.reshape(4 * TARGET_CHANNELS, source_channels, kernel, kernel).contiguous()
        )
        self.register_buffer("bias", weight[-1].contiguous())

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w]
        returns:
            latents_base: [B, 32, 2h, 2w], same dtype
        """
        padded = functional.pad(latents_source, [self.padding] * 4, mode="replicate")
        patches = functional.conv2d(padded, self.weight.to(padded.dtype), self.bias.to(padded.dtype))
        return functional.pixel_shuffle(patches, 2)


class BilinearBase(nn.Module):
    """
    Bilinear 2x upsampling of the FLUX.2 source latents (the Steppe-Flux.2 residual base).
    """

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, 32, h, w]
        returns:
            latents_base: [B, 32, 2h, 2w]
        """
        return functional.interpolate(latents_source, scale_factor=2, mode="bilinear", align_corners=False)


def build_fixed_base(base: str, task: str) -> nn.Module:
    if base == "linear":
        return LinearBase(task)
    if base == "bilinear":
        if task != "upscaler":
            raise ValueError("bilinear base needs FLUX.2 source latents")
        return BilinearBase()
    raise ValueError(base)


# ---------------------------------------------------------------------------------------------------------------------
# Networks


def make_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(MAX_NORM_GROUPS, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)


def sinusoidal_embedding(values: torch.Tensor, scale: float) -> torch.Tensor:
    """
    args:
        values: [N]
    returns:
        embedding: [N, FREQUENCY_DIM], dtype: torch.float32
    """
    half_dim = FREQUENCY_DIM // 2
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(half_dim, device=values.device, dtype=torch.float32) / half_dim
    )
    angles = values.float()[:, None] * scale * frequencies[None, :]  # [N, half_dim]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ConditioningEncoder(nn.Module):
    """
    RMS normalized MLP embedding of the noise level plus a learned constant.
    """

    def __init__(self, condition_dim: int) -> None:
        super().__init__()
        self.sigma_projection = nn.Sequential(
            nn.Linear(FREQUENCY_DIM, condition_dim), nn.SiLU(), nn.Linear(condition_dim, condition_dim)
        )
        self.constant = nn.Parameter(torch.zeros(condition_dim))

    def forward(self, sigmas: torch.Tensor) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
        returns:
            condition: [B, condition_dim]
        """
        weight_dtype = self.sigma_projection[0].weight.dtype
        condition = self.sigma_projection(sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype))
        condition = condition + self.constant.to(condition.dtype)[None]
        return functional.rms_norm(condition, (condition.shape[-1],))


class PlainResidualBlock(nn.Module):
    """
    Unconditioned residual block (source encoder), zero initialized last convolution.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm_first = make_group_norm(channels)
        self.conv_first = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm_second = make_group_norm(channels)
        self.conv_second = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.zeros_(self.conv_second.weight)
        nn.init.zeros_(self.conv_second.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.conv_first(functional.silu(self.norm_first(features)))
        return features + self.conv_second(functional.silu(self.norm_second(hidden)))


class SourceEncoder(nn.Module):
    """
    Learned 2x upsampling of the source latents: residual blocks on the source grid, pixel shuffle, projection.
    """

    def __init__(self, source_channels: int, width: int, blocks: int, output_width: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(source_channels, width, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(width) for _ in range(blocks)))
        self.upsample_norm = make_group_norm(width)
        self.upsample = nn.Conv2d(width, 4 * width, 3, padding=1)
        self.output = nn.Conv2d(width, output_width, 1)

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w]
        returns:
            features: [B, output_width, 2h, 2w]
        """
        features = self.blocks(self.input_conv(latents_source))
        features = functional.pixel_shuffle(self.upsample(functional.silu(self.upsample_norm(features))), 2)
        return self.output(features)


def window_partition(tokens: torch.Tensor) -> torch.Tensor:
    """
    args:
        tokens: [N, H, W, D]
    returns:
        windows: [N, windows, WINDOW_SIZE * WINDOW_SIZE, D]
    """
    count, height, width, dim = tokens.shape
    rows, columns = height // WINDOW_SIZE, width // WINDOW_SIZE
    tokens = tokens.reshape(count, rows, WINDOW_SIZE, columns, WINDOW_SIZE, dim).permute(0, 1, 3, 2, 4, 5)
    return tokens.reshape(count, rows * columns, WINDOW_SIZE * WINDOW_SIZE, dim)


def window_merge(windows: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    args:
        windows: [N, windows, WINDOW_SIZE * WINDOW_SIZE, D]
    returns:
        tokens: [N, H, W, D]
    """
    count, _, _, dim = windows.shape
    rows, columns = height // WINDOW_SIZE, width // WINDOW_SIZE
    windows = windows.reshape(count, rows, columns, WINDOW_SIZE, WINDOW_SIZE, dim).permute(0, 1, 3, 2, 4, 5)
    return windows.reshape(count, height, width, dim)


def shifted_window_mask(height: int, width: int, shift: int, device: torch.device) -> torch.Tensor:
    """
    Swin mask for cyclically shifted windows: tokens attend only within their original region.

    returns:
        mask: [windows, WINDOW_SIZE ** 2, WINDOW_SIZE ** 2], dtype: torch.bool, True = attend
    """
    region = torch.zeros(height, width, device=device)
    label = 0
    for row_slice in (slice(0, -WINDOW_SIZE), slice(-WINDOW_SIZE, -shift), slice(-shift, None)):
        for column_slice in (slice(0, -WINDOW_SIZE), slice(-WINDOW_SIZE, -shift), slice(-shift, None)):
            region[row_slice, column_slice] = label
            label += 1
    region_windows = window_partition(region[None, :, :, None])[0, :, :, 0]  # [windows, window tokens]
    return region_windows[:, :, None] == region_windows[:, None, :]


class TransformerBlock(nn.Module):
    """
    DiT style block with adaLN-zero modulation: (shifted) window self-attention with relative position bias
    and QK-norm, GELU MLP with a depthwise 3x3 convolution on the hidden features (Steppe-Flux.2 layout).
    """

    def __init__(self, dim: int, head_dim: int, condition_dim: int, shift: bool) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.heads = dim // head_dim
        self.shift = WINDOW_SIZE // 2 if shift else 0
        hidden = 4 * dim
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(condition_dim, 6 * dim))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.relative_bias = nn.Parameter(torch.zeros(self.heads, (2 * WINDOW_SIZE - 1) ** 2))
        coordinates = torch.stack(
            torch.meshgrid(torch.arange(WINDOW_SIZE), torch.arange(WINDOW_SIZE), indexing="ij")
        ).flatten(1)  # [2, window tokens]
        relative = coordinates[:, :, None] - coordinates[:, None, :] + WINDOW_SIZE - 1
        self.register_buffer("relative_index", relative[0] * (2 * WINDOW_SIZE - 1) + relative[1], persistent=False)
        self.feed_forward_input = nn.Linear(dim, hidden)
        self.feed_forward_conv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.feed_forward_output = nn.Linear(hidden, dim)

    def _attention(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        args:
            tokens: [N, H, W, D]
        returns:
            attended: [N, H, W, D]
        """
        count, height, width, dim = tokens.shape
        if self.shift:
            tokens = torch.roll(tokens, (-self.shift, -self.shift), dims=(1, 2))
        windows = window_partition(self.qkv(tokens))  # [N, windows, window tokens, 3D]
        num_windows, window_tokens = windows.shape[1], windows.shape[2]
        qkv = windows.reshape(count * num_windows, window_tokens, 3, self.heads, self.head_dim).permute(
            2, 0, 3, 1, 4
        )  # [3, N * windows, heads, t, Dh]
        qkv = torch.stack([self.query_norm(qkv[0]), self.key_norm(qkv[1]), qkv[2]])
        bias = self.relative_bias[:, self.relative_index].to(qkv.dtype)[None]  # [1, heads, t, t]
        if self.shift:
            mask = shifted_window_mask(height, width, self.shift, tokens.device)  # [windows, t, t]
            bias = bias.masked_fill(~mask[:, None], float("-inf"))  # [windows, heads, t, t]
            bias = bias.expand(count, -1, -1, -1, -1).reshape(
                count * num_windows, self.heads, window_tokens, window_tokens
            )
        attended = functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias)
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        attended = window_merge(self.attention_output(attended), height, width)
        if self.shift:
            attended = torch.roll(attended, (self.shift, self.shift), dims=(1, 2))
        return attended

    def _feed_forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.feed_forward_input(tokens).permute(0, 3, 1, 2)  # [N, F, H, W]
        hidden = self.feed_forward_conv(hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        args:
            tokens: [B, H, W, D]
            condition: [B, condition_dim]
        returns:
            tokens: [B, H, W, D]
        """
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(condition)[:, None, None, :].chunk(
            6, dim=-1
        )
        tokens = tokens + gate_a * self._attention(self.norm(tokens) * (1 + scale_a) + shift_a)
        return tokens + gate_f * self._feed_forward(self.norm(tokens) * (1 + scale_f) + shift_f)


class WindowTransformer(nn.Module):
    """
    Steppe-Flux.2 window transformer on the target grid. Stem: 3x3 convolution on [noisy sample (flow mode only),
    base] plus the learned source path; blocks alternate regular and shifted windows; adaLN final layer, zero
    initialized linear head. In mean mode the condition is the noise level embedding at sigma 0 (a learned constant).
    """

    def __init__(self, config: RunConfig) -> None:
        super().__init__()
        dim = config.width
        self.noisy_input = config.mode == "flow"
        self.conditioning = ConditioningEncoder(config.condition_dim)
        stem_channels = (2 if self.noisy_input else 1) * TARGET_CHANNELS
        self.input_conv = nn.Conv2d(stem_channels, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(
            SOURCE_CHANNELS[config.task], config.source_encoder_width, config.source_encoder_blocks, dim
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, config.head_dim, config.condition_dim, shift=index % 2 == 1)
            for index in range(config.depth)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 2 * dim))
        nn.init.zeros_(self.output_modulation[1].weight)
        nn.init.zeros_(self.output_modulation[1].bias)
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, TARGET_CHANNELS)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        latents_source: torch.Tensor,
        latents_base: torch.Tensor,
        noisy_samples: torch.Tensor | None = None,
        sigmas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w]
            latents_base: [B, 32, 2h, 2w]
            noisy_samples: [B, 32, 2h, 2w] (flow mode)
            sigmas: [B], values: [0...1] (flow mode)
        returns:
            output: [B, 32, 2h, 2w], velocity (flow mode) or correction of the base (mean mode)
        """
        dtype = self.input_conv.weight.dtype
        if self.noisy_input:
            stem_input = torch.cat([noisy_samples.to(dtype), latents_base.to(dtype)], dim=1)
        else:
            stem_input = latents_base.to(dtype)
            sigmas = torch.zeros(latents_source.shape[0], device=latents_source.device)
        condition = self.conditioning(sigmas)
        features = self.input_conv(stem_input) + self.source_encoder(latents_source.to(dtype))
        tokens = features.permute(0, 2, 3, 1)  # [B, H, W, D]
        for block in self.blocks:
            tokens = block(tokens, condition)
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        output = self.output(self.output_norm(tokens) * (1 + scale) + shift)  # [B, H, W, 32]
        return output.permute(0, 3, 1, 2)


class ConvMLP(nn.Module):
    """
    Simple non-linear map with the receptive field of the linear base: 3x3 convolution on the source grid, two 1x1
    GELU layers, zero initialized projection to the 2x2 target patch, pixel shuffle. Mean mode only.
    """

    def __init__(self, config: RunConfig) -> None:
        super().__init__()
        hidden = config.conv_mlp_hidden
        self.layers = nn.Sequential(
            nn.Conv2d(SOURCE_CHANNELS[config.task], hidden, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, 4 * TARGET_CHANNELS, 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, latents_source: torch.Tensor, latents_base: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w]
            latents_base: [B, 32, 2h, 2w] (unused, same signature as the transformer)
        returns:
            correction: [B, 32, 2h, 2w]
        """
        dtype = self.layers[0].weight.dtype
        return functional.pixel_shuffle(self.layers(latents_source.to(dtype)), 2)


def build_network(config: RunConfig) -> nn.Module:
    if config.architecture == "transformer":
        return WindowTransformer(config)
    if config.architecture == "conv_mlp":
        if config.mode != "mean":
            raise ValueError("conv_mlp is a mean model")
        return ConvMLP(config)
    raise ValueError(config.architecture)


# ---------------------------------------------------------------------------------------------------------------------
# Models with their bases


class MeanModel(nn.Module):
    """
    Deterministic estimate of the target: prior base (linear / bilinear) plus a learned correction.
    """

    def __init__(self, config: RunConfig) -> None:
        super().__init__()
        self.config = config
        self.prior_base = build_fixed_base(PRIOR_BASES[config.task], config.task)
        self.network = build_network(config)

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w], float32
        returns:
            latents: [B, 32, 2h, 2w], float32
        """
        prior = self.prior_base(latents_source.float())
        return prior + self.network(latents_source, prior).float()


def load_mean_model(run_name: str, dtype: torch.dtype) -> MeanModel:
    config = load_run_config(run_name)
    if config.mode != "mean":
        raise ValueError(f"{run_name} is not a mean run")
    model = MeanModel(config)
    model.network.load_state_dict(load_file(str(run_directory(run_name) / MODEL_FILE_NAME)))
    model = model.to(DEVICE).eval().requires_grad_(False)
    model.network.to(dtype)
    return model


class ResidualStatistics(nn.Module):
    def __init__(self, base: str, task: str) -> None:
        super().__init__()
        statistics = torch.load(base_statistics_path(base, task))
        self.register_buffer("mean", statistics["residual_mean"].view(1, TARGET_CHANNELS, 1, 1).float())
        self.register_buffer("std", statistics["residual_std"].view(1, TARGET_CHANNELS, 1, 1).float())


class FlowModel(nn.Module):
    """
    Rectified flow generator of the normalized residual over a base.
    """

    def __init__(self, config: RunConfig, load_base: bool) -> None:
        super().__init__()
        self.config = config
        self.network = build_network(config)
        self.statistics = ResidualStatistics(config.base, config.task)
        self.base_model: nn.Module | None = None
        if not is_learned_base(config.base):
            self.base_model = build_fixed_base(config.base, config.task)
        elif load_base:
            self.base_model = load_mean_model(inference_base_run(config.base), INFERENCE_DTYPE)

    def compute_base(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w]
        returns:
            latents_base: [B, 32, 2h, 2w], float32
        """
        return self.base_model(latents_source.float()).float()

    def to_flow_space(self, latents_target: torch.Tensor, latents_base: torch.Tensor) -> torch.Tensor:
        return (latents_target - latents_base - self.statistics.mean) / self.statistics.std

    def from_flow_space(self, samples: torch.Tensor, latents_base: torch.Tensor) -> torch.Tensor:
        return latents_base + self.statistics.mean + self.statistics.std * samples


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """
    args:
        sigmas: [...], values: [0...1], 1 is pure noise
    returns:
        shifted_sigmas: [...], values: [0...1], moved towards 1 for shift > 1 (SD3)
    """
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


# ---------------------------------------------------------------------------------------------------------------------
# Training


def compile_training_shapes(forward: callable, config: RunConfig) -> None:
    """
    Compiles forward and backward of the training shape before the training clock starts.
    """
    batch = config.batch_size
    latents_source = torch.randn(batch, SOURCE_CHANNELS[config.task], 64, 64, device=DEVICE)
    latents_base = torch.randn(batch, TARGET_CHANNELS, 128, 128, device=DEVICE)
    noisy_samples = torch.randn(batch, TARGET_CHANNELS, 128, 128, device=DEVICE)
    with torch.autocast(DEVICE, dtype=TRAINING_DTYPE):
        output = forward(latents_source, latents_base, noisy_samples, torch.rand(batch, device=DEVICE))
    output.float().square().mean().backward()
    torch.cuda.synchronize()


def train(config: RunConfig, smoke_mode: bool = False) -> None:
    if config.architecture == "none":
        print(f"{config.run_name}: fixed base, nothing to train", flush=True)
        return
    torch.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if config.mode == "mean":
        model = MeanModel(config).to(DEVICE)
    else:
        model = FlowModel(config, load_base=False).to(DEVICE)
    network = model.network
    trainable_parameters = [parameter for parameter in network.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=config.learning_rate, betas=ADAM_BETAS, weight_decay=config.weight_decay, fused=True
    )
    parameter_count = sum(parameter.numel() for parameter in trainable_parameters)
    print(f"{config.run_name}: {parameter_count / 1e6:.2f}M parameters, {asdict(config)}", flush=True)

    if config.compile_training and not smoke_mode:
        compiled_network = torch.compile(network, mode=TRAINING_COMPILE_MODE, dynamic=False)
    else:
        compiled_network = network
    if config.mode == "mean":

        def forward(latents_source, latents_base, noisy_samples, sigmas):  # noqa: ANN001, ANN202
            return compiled_network(latents_source, latents_base)
    else:

        def forward(latents_source, latents_base, noisy_samples, sigmas):  # noqa: ANN001, ANN202
            return compiled_network(latents_source, latents_base, noisy_samples, sigmas)

    network.train()
    if config.compile_training and not smoke_mode:
        compile_start_time = time.perf_counter()
        compile_training_shapes(forward, config)
        optimizer.zero_grad(set_to_none=True)
        print(f"{config.run_name}: compiled in {time.perf_counter() - compile_start_time:.0f}s", flush=True)

    training_rows, _ = split_rows()
    if config.training_fold >= 0:
        training_rows = training_rows[training_rows % 2 == config.training_fold]
    data_loader = DataLoader(
        LatentPairDataset(config.task, config.base, config.seed, training_rows),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR,
        drop_last=True,
    )
    output_directory = run_directory(config.run_name)
    summary_writer = None if smoke_mode else SummaryWriter(str(OUTPUTS_DIRECTORY / config.run_name / "tensorboard"))
    training_seconds = config.training_minutes * 60
    step = 0
    loss_sum = torch.zeros((), device=DEVICE)
    gradient_norm_max = torch.zeros((), device=DEVICE)
    batches = iterate_batches(data_loader)
    training_start_time = time.perf_counter()
    while True:
        elapsed_seconds = time.perf_counter() - training_start_time
        decay_factor = min(1.0, max(0.0, 1.0 - elapsed_seconds / training_seconds) / config.decay_fraction)
        warmup_factor = min(1.0, (step + 1) / config.warmup_steps)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = config.learning_rate * warmup_factor * decay_factor

        batch = {name: tensor.to(DEVICE, non_blocking=True).float() for name, tensor in next(batches).items()}
        latents_source, latents_target = batch["source"], batch["target"]
        if config.mode == "mean":
            latents_prior = model.prior_base(latents_source)
            with torch.autocast(DEVICE, dtype=TRAINING_DTYPE):
                correction = forward(latents_source, latents_prior, None, None)
            loss = functional.mse_loss(latents_prior + correction.float(), latents_target)
        else:
            latents_base = batch["base"] if "base" in batch else model.compute_base(latents_source)
            flow_target = model.to_flow_space(latents_target, latents_base)
            noise = torch.randn_like(flow_target)
            sigmas = shift_sigmas(
                torch.sigmoid(torch.randn(flow_target.shape[0], device=DEVICE)), config.training_sigma_shift
            )
            blend = sigmas[:, None, None, None]
            noisy_samples = (1.0 - blend) * flow_target + blend * noise
            with torch.autocast(DEVICE, dtype=TRAINING_DTYPE):
                velocity = forward(latents_source, latents_base, noisy_samples, sigmas)
            loss = functional.mse_loss(velocity.float(), noise - flow_target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, GRADIENT_CLIP_NORM)
        gradient_norm_max = torch.maximum(gradient_norm_max, gradient_norm.detach())
        optimizer.step()

        step += 1
        loss_sum += loss.detach()
        elapsed_seconds = time.perf_counter() - training_start_time
        if step % LOG_INTERVAL_STEPS == 0:
            mean_loss = loss_sum.item() / LOG_INTERVAL_STEPS
            print(f"step {step} loss {mean_loss:.4f} elapsed {elapsed_seconds:.0f}s", flush=True)
            if summary_writer is not None:
                summary_writer.add_scalar("train/loss", mean_loss, step)
                summary_writer.add_scalar("train/elapsed_seconds", elapsed_seconds, step)
                summary_writer.add_scalar("train/grad_norm_max", gradient_norm_max.item(), step)
            loss_sum.zero_()
            gradient_norm_max.zero_()
        if step >= SMOKE_STEPS if smoke_mode else elapsed_seconds >= training_seconds:
            break

    if summary_writer is not None:
        summary_writer.close()
    if smoke_mode:
        print(f"{config.run_name}: smoke run finished after {step} steps", flush=True)
        return
    output_directory.mkdir(parents=True, exist_ok=True)
    save_file(network.state_dict(), str(output_directory / MODEL_FILE_NAME))
    (output_directory / "training.json").write_text(
        json.dumps({"steps": step, "samples": step * config.batch_size, "parameters": parameter_count}, indent=2)
    )
    print(f"{config.run_name}: saved weights after {step} steps to {output_directory}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Inference


class Predictor:
    """
    Inference wrapper of a run (both tasks): `predict` maps source latents to target latents, `single_forward` runs
    what a 1-step distilled student would run (base + one network pass).
    """

    def __init__(self, run_name: str) -> None:
        self.config = load_run_config(run_name)
        self.model: nn.Module | None = None
        self.network: nn.Module | None = None

    def get_name(self) -> str:
        return self.config.run_name

    def prepare_to_benchmark(self) -> None:
        config = self.config
        if config.mode == "mean":
            if config.base != PRIOR_BASES[config.task] and config.base != "none":
                raise ValueError(f"mean runs use the prior base, got {config.base}")
            if config.architecture == "none":
                self.model = build_fixed_base(config.base, config.task).to(DEVICE).eval()
                self.network = None
                return
            self.model = load_mean_model(config.run_name, INFERENCE_DTYPE)
        else:
            model = FlowModel(config, load_base=True)
            weights_run = config.weights_from or config.run_name
            model.network.load_state_dict(load_file(str(run_directory(weights_run) / MODEL_FILE_NAME)))
            self.model = model.to(DEVICE).eval().requires_grad_(False)
            self.model.network.to(INFERENCE_DTYPE)
        self.network = self.model.network

    def compile(self) -> None:
        if self.network is not None:
            self.model.network = torch.compile(self.network, mode="reduce-overhead")
        if isinstance(self.model, FlowModel) and isinstance(self.model.base_model, MeanModel):
            self.model.base_model.network = torch.compile(self.model.base_model.network, mode="reduce-overhead")

    def uncompile(self) -> None:
        torch._dynamo.reset()
        self.prepare_to_benchmark()

    @torch.no_grad()
    def predict(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w], normalized source latents, device = "cuda"
        returns:
            latents: [B, 32, 2h, 2w], normalized FLUX.2 latents, dtype: torch.float32
        """
        config = self.config
        if config.mode == "mean":
            return self.model(latents_source.float()).float()
        model = self.model
        batch_size, _, height, width = latents_source.shape
        latents_base = model.compute_base(latents_source)
        generator = torch.Generator(device=latents_source.device).manual_seed(config.inference_seed)
        samples = config.initial_noise_scale * torch.randn(
            (batch_size, TARGET_CHANNELS, 2 * height, 2 * width), generator=generator, device=latents_source.device
        )
        if config.low_band_noise_scale != 1.0:
            pool = 4
            low_band = functional.interpolate(functional.avg_pool2d(samples, pool), scale_factor=pool, mode="nearest")
            samples = samples - (1.0 - config.low_band_noise_scale) * low_band
        sampling_sigmas = shift_sigmas(
            torch.linspace(1.0, 0.0, config.sampling_steps + 1, device=latents_source.device), config.sampling_shift
        )
        source_input = latents_source.to(INFERENCE_DTYPE)
        base_input = latents_base.to(INFERENCE_DTYPE)
        for current_sigma, next_sigma in zip(sampling_sigmas[:-1], sampling_sigmas[1:]):
            velocity = model.network(
                source_input, base_input, samples.to(INFERENCE_DTYPE), current_sigma.expand(batch_size)
            )
            samples = samples + (next_sigma - current_sigma) * velocity.float()
        latents = model.from_flow_space(samples, latents_base).float()
        if config.base_low_band_pool:
            pool = config.base_low_band_pool
            generated_residual = latents - latents_base
            low_band = functional.interpolate(
                functional.avg_pool2d(generated_residual, pool), scale_factor=pool, mode="bilinear", align_corners=False
            )
            latents = latents - low_band
        return latents

    @torch.no_grad()
    def predict_base(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        returns:
            latents_base: [B, 32, 2h, 2w], the deterministic base of a flow run (or the mean prediction), float32
        """
        if self.config.mode == "mean":
            return self.predict(latents_source)
        return self.model.compute_base(latents_source)

    @torch.no_grad()
    def single_forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w], device = "cuda"
        returns:
            output: [B, 32, 2h, 2w], any dtype
        """
        if self.config.mode == "mean":
            return self.predict(latents_source)
        batch_size, _, height, width = latents_source.shape
        latents_base = self.model.compute_base(latents_source).to(INFERENCE_DTYPE)
        noisy_samples = torch.randn(
            (batch_size, TARGET_CHANNELS, 2 * height, 2 * width), device=latents_source.device, dtype=INFERENCE_DTYPE
        )
        sigmas = torch.ones(batch_size, device=latents_source.device)
        return self.model.network(latents_source.to(INFERENCE_DTYPE), latents_base, noisy_samples, sigmas)
