import math
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
import torch.utils.checkpoint
import vaezip
from diffusers import AutoencoderKLQwenImage21
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from interface import Upscaler

RUN_NAME = "run_0021"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIRECTORIES = (REPOSITORY_ROOT / "data" / "training" / "qwen_4klsdb_40k",)
# Sampling weight of each dataset directory (same order): a sample first draws its dataset, then a block uniformly.
DATASET_WEIGHTS = (1.0,)
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "outputs" / "research" / "ar04_qwen_image_2_1" / RUN_NAME / "checkpoints"
TENSORBOARD_DIRECTORY = REPOSITORY_ROOT / "outputs" / "research" / "ar04_qwen_image_2_1" / RUN_NAME / "tensorboard"
MODEL_FILE_NAME = "model.safetensors"

DEVICE = "cuda"
SEED = 0
LATENT_CHANNELS = 64

# Pixel re-encode base (scripts/data/encode_qwen_pixel_base.py): precomputed for training, recomputed with the VAE at inference.
BASE_DIRECTORY = REPOSITORY_ROOT / "data" / "training" / "qwen_4klsdb_40k_pixel_base"
BASE_KEY = "latents_1024_base"
DECODER_PATH = REPOSITORY_ROOT / "models" / "texture-fix-vae-for-qwen-image-2.1"
ENCODER_PATH = REPOSITORY_ROOT / "models" / "Qwen-Image-2.1" / "vae"
PIXEL_BASE_CHUNK = 2

# Decoder aware loss (round 6): the frozen texture-fix decoder decodes random latent crops of the x0 prediction and of
# the target; pixel MSE on the crop centre, 2x pooled (fully determined by the input). For the flow it is applied only
# to samples with sigma < DECODER_LOSS_MAX_SIGMA, where x0 ~ the final sample (round 4: at high sigma it biases the
# velocity field).
DECODER_LOSS_WEIGHT = 1000.0
DECODER_LOSS_POOLING = 2
DECODER_LOSS_SAMPLES = 4
DECODER_LOSS_MAX_SIGMA = 0.3
DECODER_CROP_CORE = 8
DECODER_CROP_MARGIN = 2
LATENT_COMPRESSION = 16

# Source (low resolution input) of a training pair: `latents_512` is the bilinear downscale used by the benchmark.
SOURCE_KEY_WEIGHTS = {"latents_512": 1.0}
TARGET_KEY = "latents_1024"

# Architecture (autoresearch_2 recipe): plain window transformer on the full resolution latent grid. DiT style
# adaLN-zero blocks, shifted 8x8 windows with a learned relative position bias, QK-norm, GELU MLP (hidden 4D) with a
# depthwise 3x3 conv on the hidden, RMS normed condition vector, learned source path (residual blocks at the source
# resolution + pixel shuffle) added to the stem features.
TRANSFORMER_WIDTH = 384
TRANSFORMER_DEPTH = 12
TRANSFORMER_HEAD_DIM = 64
MLP_HIDDEN = 4 * TRANSFORMER_WIDTH
QK_NORM = True
CONDITION_NORM = True
SOURCE_ENCODER_BLOCKS = 2
CONDITION_DIM = 512
FREQUENCY_DIM = 256
MAX_NORM_GROUPS = 32
SIGMA_SCALE = 1000.0
WINDOW_SIZE = 8
ROPE_BASE = 100.0
GRADIENT_CHECKPOINTING = False

# "residual": the flow runs on r = (x - bilinear(source) - RESIDUAL_MEAN) / RESIDUAL_STD (per channel); "direct": on x.
PARAMETERIZATION = "residual"
# Per channel std of latents_1024 - bilinear 2x(latents_512) on qwen_4klsdb_40k (dev/autoresearch_4/latent_statistics.py).
# Per channel mean of the same residual (full dataset).
RESIDUAL_MEAN = (-0.008, -0.244, 0.393, -0.486, -0.107, 0.059, -0.300, 0.003, -0.314, -0.115, -0.176, 0.222, -0.567, -0.079, -0.159, 0.062, -0.039, -0.235, -0.436, -0.082, -0.317, 0.167, 0.314, -0.122, -0.139, 0.288, -0.133, 0.189, -0.063, 0.333, 0.044, 0.005, -0.178, -0.087, 0.260, 0.764, -0.125, 0.141, -0.181, 0.217, 0.039, -0.028, -0.145, -0.161, 0.063, -0.394, 0.053, 0.203, -0.096, -0.000, 0.060, 0.161, -0.157, 0.166, 0.504, 0.032, -0.013, 0.015, 0.504, 0.190, -0.233, -0.072, 0.487, -0.277)
DELTA_MEAN = (0.094, -0.041, 0.146, 0.221, 0.144, -0.191, 0.136, 0.001, -0.059, 0.574, 0.050, -0.187, -0.220, 0.070, -0.122, 0.019, 0.207, 0.188, -0.462, -0.047, 0.215, -0.080, 0.123, -0.119, 0.189, -0.272, 0.233, -0.424, 0.251, -0.229, 0.129, 0.254, -0.014, 0.483, -0.163, 0.041, 0.016, -0.247, 0.216, 0.071, 0.308, -0.039, -0.076, 0.432, 0.385, -0.033, -0.065, -0.301, -0.351, -0.290, -0.053, 0.152, -0.181, 0.156, -0.255, -0.176, 0.359, -0.197, -0.349, 0.275, 0.259, 0.270, -0.290, -0.018)
DELTA_STD = (0.532, 0.400, 0.304, 0.389, 0.407, 0.384, 0.347, 0.353, 0.457, 0.332, 0.340, 0.396, 0.431, 0.373, 0.393, 0.272, 0.431, 0.401, 0.485, 0.336, 0.518, 0.372, 0.347, 0.293, 0.332, 0.325, 0.403, 0.361, 0.406, 0.399, 0.414, 0.317, 0.395, 0.466, 0.315, 0.490, 0.420, 0.434, 0.453, 0.284, 0.350, 0.263, 0.499, 0.363, 0.425, 0.380, 0.326, 0.349, 0.415, 0.297, 0.440, 0.301, 0.265, 0.319, 0.362, 0.326, 0.358, 0.377, 0.475, 0.416, 0.339, 0.489, 0.392, 0.371)
RESIDUAL_STD = (0.662, 0.654, 0.609, 0.575, 0.735, 0.596, 0.552, 0.605, 0.721, 0.502, 0.575, 0.745, 0.675, 0.615, 0.760, 0.540, 0.639, 0.639, 0.732, 0.573, 0.735, 0.574, 0.680, 0.561, 0.600, 0.452, 0.677, 0.599, 0.631, 0.516, 0.695, 0.553, 0.620, 0.637, 0.519, 0.721, 0.692, 0.711, 0.692, 0.516, 0.654, 0.464, 0.784, 0.494, 0.596, 0.594, 0.449, 0.513, 0.567, 0.507, 0.664, 0.484, 0.465, 0.480, 0.582, 0.543, 0.584, 0.535, 0.702, 0.684, 0.612, 0.633, 0.688, 0.635)

TRAINING_TIME_SECONDS = 30 * 60
CHECKPOINT_FRACTIONS = (0.25, 0.5, 0.75)
SMOKE_STEPS = 3
BATCH_SIZE = 16
NUM_WORKERS = 6
PREFETCH_FACTOR = 4
LEARNING_RATE = 1.7e-3
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 1000
DECAY_FRACTION = 0.5
GRADIENT_CLIP_NORM = 1.0
TRAINING_SIGMA_SHIFT = 1.0
# Loss weight of the velocity error above HIGH_FREQUENCY_CUTOFF (cycles per latent pixel, half Nyquist): the Qwen
# decoder turns token level latent errors into colour errors (dev/autoresearch_4/error_decomposition.py).
HIGH_FREQUENCY_LOSS_WEIGHT = 16.0
HIGH_FREQUENCY_CUTOFF = 0.25
LOG_INTERVAL_STEPS = 100
TRAINING_DTYPE = torch.bfloat16
TRAINING_COMPILE_MODE = "max-autotune-no-cudagraphs"

NUM_SAMPLING_STEPS = 30
SAMPLING_SIGMA_SHIFT = 4.0
INITIAL_NOISE_SCALE = 1.0
INFERENCE_SEED = 0
INFERENCE_DTYPE = torch.bfloat16


class LatentPairDataset(Dataset):
    """
    Infinite stream of (target, source) pairs; the source key is drawn per sample by SOURCE_KEY_WEIGHTS.
    Deterministic for an index: same SEED means identical batches across runs with the same data settings.
    """

    def __init__(self) -> None:
        self.dataset_block_paths = [sorted(directory.glob("block_*.vz.safetensors")) for directory in DATASET_DIRECTORIES]
        dataset_weights = np.array(DATASET_WEIGHTS, dtype=np.float64)
        self.dataset_probabilities = dataset_weights / dataset_weights.sum()
        self.source_keys = list(SOURCE_KEY_WEIGHTS)
        weights = np.array(list(SOURCE_KEY_WEIGHTS.values()), dtype=np.float64)
        self.source_probabilities = weights / weights.sum()

    def __len__(self) -> int:
        return 1_000_000_000

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        returns:
            latents_target: [C, 64, 64], dtype: torch.float32
            latents_source: [C, 32, 32], dtype: torch.float32
            latents_base: [C, 64, 64], pixel re-encode base, dtype: torch.float32
        """
        random_generator = np.random.default_rng([SEED, index])
        dataset_index = int(random_generator.choice(len(self.dataset_block_paths), p=self.dataset_probabilities))
        block_paths = self.dataset_block_paths[dataset_index]
        block_index = int(random_generator.integers(0, len(block_paths)))
        source_key = self.source_keys[int(random_generator.choice(len(self.source_keys), p=self.source_probabilities))]
        encoded_block = vaezip.load(block_paths[block_index])
        latents_target = encoded_block[TARGET_KEY].decode(dtype=torch.float32)[0]
        latents_source = encoded_block[source_key].decode(dtype=torch.float32)[0]
        base_path = BASE_DIRECTORY / block_paths[block_index].name
        latents_base = vaezip.load(base_path)[BASE_KEY].decode(dtype=torch.float32)[0]
        return latents_target, latents_source, latents_base


def iterate_batches(data_loader: DataLoader) -> Iterator[tuple[torch.Tensor, ...]]:
    while True:
        yield from data_loader


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """
    Moves noise levels towards pure noise for shift > 1, as in SD3.

    args:
        sigmas: [...], values: [0...1], 1 is pure noise
    returns:
        shifted_sigmas: [...], values: [0...1], 1 is pure noise
    """
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


def sample_training_sigmas(batch_size: int, device: str) -> torch.Tensor:
    """
    returns:
        sigmas: [B], values: [0...1], logit-normal distributed and shifted
    """
    return shift_sigmas(torch.sigmoid(torch.randn(batch_size, device=device)), TRAINING_SIGMA_SHIFT)


def align_source(latents_source: torch.Tensor) -> torch.Tensor:
    """
    args:
        latents_source: [B, C, H, W]
    returns:
        latents_aligned: [B, C, 2H, 2W], bilinear
    """
    return functional.interpolate(latents_source, scale_factor=2, mode="bilinear", align_corners=False)


def residual_scale(device: torch.device | str) -> torch.Tensor:
    """
    returns:
        scale: [1, C, 1, 1], dtype: torch.float32
    """
    return torch.tensor(RESIDUAL_STD, device=device, dtype=torch.float32)[None, :, None, None]


def residual_offset(device: torch.device | str) -> torch.Tensor:
    """
    returns:
        offset: [1, C, 1, 1], dtype: torch.float32
    """
    return torch.tensor(RESIDUAL_MEAN, device=device, dtype=torch.float32)[None, :, None, None]


def to_flow_space(
    latents_target: torch.Tensor, latents_source: torch.Tensor, latents_base: torch.Tensor
) -> torch.Tensor:
    """
    args:
        latents_target: [B, C, 2H, 2W]
        latents_source: [B, C, H, W]
        latents_base: [B, C, 2H, 2W], pixel re-encode base
    returns:
        flow_target: [B, C, 2H, 2W], the normalized delta over the base the flow generates
    """
    device = latents_target.device
    return (latents_target - latents_base - delta_offset(device)) / delta_scale(device)


def from_flow_space(samples: torch.Tensor, latents_source: torch.Tensor, latents_base: torch.Tensor) -> torch.Tensor:
    """
    args:
        samples: [B, C, 2H, 2W], generated flow samples, dtype: torch.float32
        latents_source: [B, C, H, W], dtype: torch.float32
        latents_base: [B, C, 2H, 2W], dtype: torch.float32
    returns:
        latents: [B, C, 2H, 2W]
    """
    return latents_base + delta_offset(samples.device) + delta_scale(samples.device) * samples


def delta_offset(device: torch.device | str) -> torch.Tensor:
    return torch.tensor(DELTA_MEAN, device=device, dtype=torch.float32)[None, :, None, None]


def delta_scale(device: torch.device | str) -> torch.Tensor:
    return torch.tensor(DELTA_STD, device=device, dtype=torch.float32)[None, :, None, None]


def frequency_weighted_mse(error: torch.Tensor) -> torch.Tensor:
    """
    MSE with the spectral energy above HIGH_FREQUENCY_CUTOFF weighted by HIGH_FREQUENCY_LOSS_WEIGHT (equal to the plain
    MSE when the weight is 1, by Parseval).

    args:
        error: [B, C, H, W], dtype: torch.float32
    returns:
        loss: [], dtype: torch.float32
    """
    height, width = error.shape[-2:]
    spectrum = torch.fft.fft2(error, norm="ortho")
    radius = torch.sqrt(
        torch.fft.fftfreq(height, device=error.device)[:, None] ** 2
        + torch.fft.fftfreq(width, device=error.device)[None, :] ** 2
    )  # [H, W]
    weights = torch.where(radius > HIGH_FREQUENCY_CUTOFF, HIGH_FREQUENCY_LOSS_WEIGHT, 1.0)
    return (spectrum.abs().square() * weights).mean()


class PixelBase:
    """
    Deterministic on-manifold part of the upscale: E(bicubic 2x(D(latents_512))) with the texture-fix decoder and the
    official encoder (bf16), exactly as scripts/data/encode_qwen_pixel_base.py builds the training bases.
    """

    def __init__(self) -> None:
        self.decoder = AutoencoderKLQwenImage21.from_pretrained(str(DECODER_PATH), torch_dtype=torch.bfloat16)
        self.decoder = self.decoder.to(DEVICE).eval().requires_grad_(False)
        self.encoder = AutoencoderKLQwenImage21.from_pretrained(str(ENCODER_PATH), torch_dtype=torch.bfloat16)
        self.encoder = self.encoder.to(DEVICE).eval().requires_grad_(False)
        shape = (1, LATENT_CHANNELS, 1, 1, 1)
        self.mean = torch.tensor(self.decoder.config.latents_mean, device=DEVICE).view(shape)
        self.std = torch.tensor(self.decoder.config.latents_std, device=DEVICE).view(shape)

    @torch.no_grad()
    def __call__(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, H, W], normalized
        returns:
            latents_base: [B, C, 2H, 2W], normalized, dtype: torch.float32
        """
        bases = []
        for start in range(0, latents_source.shape[0], PIXEL_BASE_CHUNK):
            chunk = latents_source[start : start + PIXEL_BASE_CHUNK].float().unsqueeze(2)
            denormalized = (chunk * self.std + self.mean).to(torch.bfloat16)
            pixels = self.decoder.decode(denormalized, return_dict=False)[0].float()[:, :3, 0]
            pixels = ((pixels + 1.0) / 2.0).clamp(0, 1)
            upscaled = functional.interpolate(pixels, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
            rgba = torch.cat([upscaled, torch.ones_like(upscaled[:, :1])], dim=1) * 2.0 - 1.0
            encoded = self.encoder.encode(rgba.unsqueeze(2).to(torch.bfloat16)).latent_dist.mode().float()
            bases.append(((encoded - self.mean) / self.std)[:, :, 0])
        return torch.cat(bases)


class CropDecoder:
    """
    Frozen bf16 texture-fix Qwen-Image 2.1 decoder for latent crops, differentiable with respect to the latents.
    """

    def __init__(self) -> None:
        model = AutoencoderKLQwenImage21.from_pretrained(str(DECODER_PATH), torch_dtype=torch.bfloat16)
        self.model = model.to(DEVICE).eval().requires_grad_(False)
        shape = (1, LATENT_CHANNELS, 1, 1, 1)
        self.mean = torch.tensor(model.config.latents_mean, device=DEVICE).view(shape)
        self.std = torch.tensor(model.config.latents_std, device=DEVICE).view(shape)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, C, h, w], normalized
        returns:
            pixels: [B, 3, 16h, 16w], channel_order: RGB, pixel_values: [-1...1] (not clamped), dtype: torch.bfloat16
        """
        denormalized = (latents.float().unsqueeze(2) * self.std + self.mean).to(torch.bfloat16)
        return self.model.decode(denormalized, return_dict=False)[0][:, :3, 0]


def decoder_crop_loss(
    decoder: CropDecoder, latents_prediction: torch.Tensor, latents_target: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """
    Pixel MSE between decoded crops of the prediction and the target, on the crop centre, optionally pooled.

    args:
        latents_prediction: [K, C, H, W], differentiable
        latents_target: [K, C, H, W]
    returns:
        loss: [], dtype: torch.float32
    """
    size = DECODER_CROP_CORE + 2 * DECODER_CROP_MARGIN
    height, width = latents_prediction.shape[-2:]
    tops = torch.randint(0, height - size + 1, (latents_prediction.shape[0],), generator=generator).tolist()
    lefts = torch.randint(0, width - size + 1, (latents_prediction.shape[0],), generator=generator).tolist()
    crops_prediction = torch.stack(
        [latents[:, top : top + size, left : left + size] for latents, top, left in zip(latents_prediction, tops, lefts)]
    )  # [K, C, size, size]
    crops_target = torch.stack(
        [latents[:, top : top + size, left : left + size] for latents, top, left in zip(latents_target, tops, lefts)]
    )
    start = LATENT_COMPRESSION * DECODER_CROP_MARGIN
    end = start + LATENT_COMPRESSION * DECODER_CROP_CORE
    pixels_prediction = decoder.decode(crops_prediction)[..., start:end, start:end].float()
    with torch.no_grad():
        pixels_target = decoder.decode(crops_target)[..., start:end, start:end].float()
    if DECODER_LOSS_POOLING > 1:
        pixels_prediction = functional.avg_pool2d(pixels_prediction, DECODER_LOSS_POOLING)
        pixels_target = functional.avg_pool2d(pixels_target, DECODER_LOSS_POOLING)
    return functional.mse_loss(pixels_prediction, pixels_target)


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
    )  # [half_dim]
    angles = values.float()[:, None] * scale * frequencies[None, :]  # [N, half_dim]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ConditioningEncoder(nn.Module):
    """
    MLP embedding of the noise level, optionally RMS normalized.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sigma_projection = nn.Sequential(
            nn.Linear(FREQUENCY_DIM, CONDITION_DIM), nn.SiLU(), nn.Linear(CONDITION_DIM, CONDITION_DIM)
        )

    def forward(self, sigmas: torch.Tensor) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
        returns:
            condition: [B, CONDITION_DIM]
        """
        weight_dtype = self.sigma_projection[0].weight.dtype
        condition = self.sigma_projection(sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype))
        return functional.rms_norm(condition, (condition.shape[-1],)) if CONDITION_NORM else condition


class PlainResidualBlock(nn.Module):
    """
    Unconditioned residual block (source encoder). The last convolution is zero initialized.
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
    Learned 2x upsampling of the source latents: residual blocks at the source resolution and pixel shuffle.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(LATENT_CHANNELS, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(channels) for _ in range(SOURCE_ENCODER_BLOCKS)))
        self.upsample_norm = make_group_norm(channels)
        self.upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, H, W]
        returns:
            features: [B, channels, 2H, 2W]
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
    Swin attention mask for cyclically shifted windows: tokens attend only within their original region.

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
    DiT style block with adaLN-zero modulation: (shifted) window self-attention with a learned relative position
    bias and QK-norm, GELU MLP with a depthwise 3x3 convolution on the hidden features.
    """

    def __init__(self, dim: int, shift: bool) -> None:
        super().__init__()
        self.heads = dim // TRANSFORMER_HEAD_DIM
        self.shift = WINDOW_SIZE // 2 if shift else 0
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(CONDITION_DIM, 6 * dim))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        self.key_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        coordinates = torch.stack(
            torch.meshgrid(torch.arange(WINDOW_SIZE), torch.arange(WINDOW_SIZE), indexing="ij")
        ).flatten(1).float()  # [2, window tokens]
        quarter = TRANSFORMER_HEAD_DIM // 4
        frequencies = ROPE_BASE ** (-torch.arange(quarter, dtype=torch.float32) / quarter)  # [Dh / 4]
        angles = torch.cat(
            [coordinates[0][:, None] * frequencies[None], coordinates[1][:, None] * frequencies[None]], dim=1
        )  # [window tokens, Dh / 2]
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        self.feed_forward_input = nn.Linear(dim, MLP_HIDDEN)
        self.feed_forward_conv = nn.Conv2d(MLP_HIDDEN, MLP_HIDDEN, 3, padding=1, groups=MLP_HIDDEN)
        self.feed_forward_output = nn.Linear(MLP_HIDDEN, dim)

    def _rotate(self, features: torch.Tensor) -> torch.Tensor:
        """
        Axial 2D rotary embedding of the window coordinates (rows on the first half of the pairs, columns on the second).

        args:
            features: [N, heads, window tokens, Dh]
        returns:
            features: [N, heads, window tokens, Dh], same dtype
        """
        cosine = self.rope_cos.to(features.dtype)
        sine = self.rope_sin.to(features.dtype)
        even, odd = features[..., 0::2], features[..., 1::2]
        rotated = torch.stack([even * cosine - odd * sine, even * sine + odd * cosine], dim=-1)
        return rotated.flatten(-2)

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
        qkv = windows.reshape(count * num_windows, window_tokens, 3, self.heads, TRANSFORMER_HEAD_DIM).permute(
            2, 0, 3, 1, 4
        )  # [3, N * windows, heads, t, Dh]
        query, key = (self.query_norm(qkv[0]), self.key_norm(qkv[1])) if QK_NORM else (qkv[0], qkv[1])
        attended = functional.scaled_dot_product_attention(self._rotate(query), self._rotate(key), qkv[2])
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        attended = window_merge(self.attention_output(attended), height, width)
        if self.shift:
            attended = torch.roll(attended, (self.shift, self.shift), dims=(1, 2))
        return attended

    def _feed_forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.feed_forward_input(tokens).permute(0, 3, 1, 2)  # [N, hidden, H, W]
        hidden = self.feed_forward_conv(hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        args:
            tokens: [B, H, W, D]
            condition: [B, CONDITION_DIM]
        returns:
            tokens: [B, H, W, D]
        """
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(condition)[:, None, None, :].chunk(6, dim=-1)
        tokens = tokens + gate_a * self._attention(self.norm(tokens) * (1 + scale_a) + shift_a)
        return tokens + gate_f * self._feed_forward(self.norm(tokens) * (1 + scale_f) + shift_f)


class UpscalerWindowTransformer(nn.Module):
    """
    Window transformer on the full resolution latent grid: 3x3 convolution stem on the noisy sample and the bilinear
    aligned source, plus the learned source path; TRANSFORMER_DEPTH blocks alternating regular and shifted windows;
    adaLN final layer and zero initialized linear velocity head.
    """

    def __init__(self) -> None:
        super().__init__()
        dim = TRANSFORMER_WIDTH
        self.conditioning = ConditioningEncoder()
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(dim)
        self.blocks = nn.ModuleList(TransformerBlock(dim, shift=index % 2 == 1) for index in range(TRANSFORMER_DEPTH))
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(CONDITION_DIM, 2 * dim))
        nn.init.zeros_(self.output_modulation[1].weight)
        nn.init.zeros_(self.output_modulation[1].bias)
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, LATENT_CHANNELS)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self, noisy_samples: torch.Tensor, sigmas: torch.Tensor, latents_source: torch.Tensor, latents_base: torch.Tensor
    ) -> torch.Tensor:
        """
        args:
            noisy_samples: [B, C, 2H, 2W]
            sigmas: [B], values: [0...1], 1 is pure noise
            latents_source: [B, C, H, W]
            latents_base: [B, C, 2H, 2W], pixel re-encode base
        returns:
            velocity: [B, C, 2H, 2W]
        """
        condition = self.conditioning(sigmas)
        latents_source = latents_source.to(noisy_samples.dtype)
        stacked = torch.cat([noisy_samples, latents_base.to(noisy_samples.dtype)], dim=1)  # [B, 2C, 2H, 2W]
        features = self.input_conv(stacked) + self.source_encoder(latents_source)  # [B, D, 2H, 2W]
        tokens = features.permute(0, 2, 3, 1)  # [B, 2H, 2W, D]
        for block in self.blocks:
            if GRADIENT_CHECKPOINTING and self.training:
                tokens = torch.utils.checkpoint.checkpoint(block, tokens, condition, use_reentrant=False)
            else:
                tokens = block(tokens, condition)
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        velocity = self.output(self.output_norm(tokens) * (1 + scale) + shift)  # [B, 2H, 2W, C]
        return velocity.permute(0, 3, 1, 2)


def build_model() -> nn.Module:
    return UpscalerWindowTransformer()


COMPILED_MODULE_TYPES = (TransformerBlock, SourceEncoder)


class Run0021Upscaler(Upscaler):
    """
    run_0017 (delta flow over the pixel re-encode base) + decoder aware loss only on samples with sigma < 0.3
    (x0 ~ final sample there), weight 1000.0, 2x pooled pixels; sampler 30 / 4 / 1.0 (round 5 sweep).
    """

    def __init__(self) -> None:
        self.model: nn.Module | None = None
        self.pixel_base: PixelBase | None = None

    def _compile_training_shapes(self, model: nn.Module) -> None:
        """
        Compiles forward and backward of the training shape before the training clock starts.
        """
        noisy_samples = torch.randn(BATCH_SIZE, LATENT_CHANNELS, 64, 64, device=DEVICE)
        latents_source = torch.randn(BATCH_SIZE, LATENT_CHANNELS, 32, 32, device=DEVICE)
        latents_base = torch.randn(BATCH_SIZE, LATENT_CHANNELS, 64, 64, device=DEVICE)
        with torch.autocast(DEVICE, dtype=TRAINING_DTYPE):
            velocity = model(noisy_samples, torch.rand(BATCH_SIZE, device=DEVICE), latents_source, latents_base)
        velocity.float().square().mean().backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

    def train(self, smoke_mode: bool = False) -> None:
        torch.manual_seed(SEED)
        torch.backends.cudnn.benchmark = True
        model = build_model().to(DEVICE)
        forward_model = model if smoke_mode else torch.compile(model, mode=TRAINING_COMPILE_MODE, dynamic=False)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, betas=ADAM_BETAS, weight_decay=WEIGHT_DECAY, fused=True
        )
        data_loader = DataLoader(
            LatentPairDataset(),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            prefetch_factor=PREFETCH_FACTOR,
            drop_last=True,
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        print(f"{RUN_NAME}: {parameter_count / 1e6:.2f}M parameters", flush=True)

        model.train()
        if not smoke_mode:
            compile_start_time = time.perf_counter()
            self._compile_training_shapes(forward_model)
            print(f"{RUN_NAME}: compiled in {time.perf_counter() - compile_start_time:.0f}s", flush=True)

        summary_writer = None if smoke_mode else SummaryWriter(str(TENSORBOARD_DIRECTORY))
        step = 0
        next_checkpoint_index = 0
        loss_sum = torch.zeros((), device=DEVICE)
        decoder_loss_sum = torch.zeros((), device=DEVICE)
        decoder = CropDecoder()
        crop_generator = torch.Generator().manual_seed(SEED)
        gradient_norm_max = torch.zeros((), device=DEVICE)
        batches = iterate_batches(data_loader)
        training_start_time = time.perf_counter()
        while True:
            elapsed_seconds = time.perf_counter() - training_start_time
            decay_factor = min(1.0, max(0.0, 1.0 - elapsed_seconds / TRAINING_TIME_SECONDS) / DECAY_FRACTION)
            warmup_factor = min(1.0, (step + 1) / WARMUP_STEPS)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = LEARNING_RATE * warmup_factor * decay_factor

            latents_target, latents_source, latents_base = (
                tensor.to(DEVICE, non_blocking=True) for tensor in next(batches)
            )
            flow_target = to_flow_space(latents_target, latents_source, latents_base)  # [B, C, 64, 64]
            noise = torch.randn_like(flow_target)
            sigmas = sample_training_sigmas(flow_target.shape[0], DEVICE)  # [B]
            blend = sigmas[:, None, None, None]
            noisy_samples = (1.0 - blend) * flow_target + blend * noise
            with torch.autocast(DEVICE, dtype=TRAINING_DTYPE):
                velocity = forward_model(noisy_samples, sigmas, latents_source, latents_base)
            flow_loss = frequency_weighted_mse(velocity.float() - (noise - flow_target))
            low_sigma = (sigmas < DECODER_LOSS_MAX_SIGMA).nonzero().flatten()[:DECODER_LOSS_SAMPLES]
            if low_sigma.numel() > 0:
                x0_prediction = noisy_samples[low_sigma] - blend[low_sigma] * velocity[low_sigma].float()
                latents_prediction = from_flow_space(
                    x0_prediction, latents_source[low_sigma], latents_base[low_sigma]
                )  # [K, C, 64, 64]
                decoder_loss = decoder_crop_loss(
                    decoder, latents_prediction, latents_target[low_sigma], crop_generator
                )
            else:
                decoder_loss = torch.zeros((), device=DEVICE)
            loss = flow_loss + DECODER_LOSS_WEIGHT * decoder_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            gradient_norm_max = torch.maximum(gradient_norm_max, gradient_norm.detach())
            optimizer.step()

            step += 1
            loss_sum += flow_loss.detach()
            decoder_loss_sum += decoder_loss.detach()
            elapsed_seconds = time.perf_counter() - training_start_time
            if step % LOG_INTERVAL_STEPS == 0:
                mean_loss = loss_sum.item() / LOG_INTERVAL_STEPS
                mean_decoder_loss = decoder_loss_sum.item() / LOG_INTERVAL_STEPS
                print(
                    f"step {step} loss {mean_loss:.4f} decoder_loss {mean_decoder_loss:.2e} elapsed {elapsed_seconds:.0f}s",
                    flush=True,
                )
                if summary_writer is not None:
                    summary_writer.add_scalar("train/loss", mean_loss, step)
                    summary_writer.add_scalar("train/decoder_loss", mean_decoder_loss, step)
                    summary_writer.add_scalar("train/elapsed_seconds", elapsed_seconds, step)
                    summary_writer.add_scalar("train/samples", step * BATCH_SIZE, step)
                    summary_writer.add_scalar("train/grad_norm_max", gradient_norm_max.item(), step)
                loss_sum.zero_()
                decoder_loss_sum.zero_()
                gradient_norm_max.zero_()

            if (
                not smoke_mode
                and next_checkpoint_index < len(CHECKPOINT_FRACTIONS)
                and elapsed_seconds >= CHECKPOINT_FRACTIONS[next_checkpoint_index] * TRAINING_TIME_SECONDS
            ):
                percent = round(CHECKPOINT_FRACTIONS[next_checkpoint_index] * 100)
                OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
                save_file(model.state_dict(), str(OUTPUT_DIRECTORY / f"checkpoint_{percent:03d}pct.safetensors"))
                print(f"{RUN_NAME}: checkpoint {percent}% at step {step}", flush=True)
                next_checkpoint_index += 1

            if step >= SMOKE_STEPS if smoke_mode else elapsed_seconds >= TRAINING_TIME_SECONDS:
                break

        if summary_writer is not None:
            summary_writer.close()
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        save_file(model.state_dict(), str(OUTPUT_DIRECTORY / MODEL_FILE_NAME))
        print(f"{RUN_NAME}: saved weights after {step} steps to {OUTPUT_DIRECTORY}", flush=True)

    def prepare_to_benchmark(self) -> None:
        model = build_model()
        model.load_state_dict(load_file(str(OUTPUT_DIRECTORY / MODEL_FILE_NAME)))
        self.model = model.to(DEVICE, INFERENCE_DTYPE).eval().requires_grad_(False)
        if self.pixel_base is None:
            self.pixel_base = PixelBase()

    def compile(self) -> None:
        self.model = torch.compile(self.model, mode="reduce-overhead")

    @torch.no_grad()
    def upscale(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, C, H, W], dtype = float32 (or float16, bfloat16), device = "cuda"
        returns:
            latents: [B, C, 2H, 2W], same dtype as the input
        """
        batch_size, channels, height, width = latents.shape
        generator = torch.Generator(device=latents.device).manual_seed(INFERENCE_SEED)
        samples = INITIAL_NOISE_SCALE * torch.randn(
            (batch_size, channels, 2 * height, 2 * width), generator=generator, device=latents.device
        )  # float32
        latents_source = latents.to(INFERENCE_DTYPE)
        latents_base = self.pixel_base(latents)  # float32
        sampling_sigmas = shift_sigmas(
            torch.linspace(1.0, 0.0, NUM_SAMPLING_STEPS + 1, device=latents.device), SAMPLING_SIGMA_SHIFT
        )
        for current_sigma, next_sigma in zip(sampling_sigmas[:-1], sampling_sigmas[1:]):
            velocity = self.model(
                samples.to(INFERENCE_DTYPE),
                current_sigma.expand(batch_size),
                latents_source,
                latents_base.to(INFERENCE_DTYPE),
            )
            samples = samples + (next_sigma - current_sigma) * velocity.float()
        return from_flow_space(samples, latents.float(), latents_base).to(latents.dtype)

    @torch.no_grad()
    def single_forward(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, C, H, W], dtype = float32 (or float16, bfloat16), device = "cuda"
        returns:
            velocity: [B, C, 2H, 2W], dtype: INFERENCE_DTYPE
        """
        batch_size, channels, height, width = latents.shape
        noisy_samples = torch.randn(
            (batch_size, channels, 2 * height, 2 * width), device=latents.device, dtype=INFERENCE_DTYPE
        )
        sigmas = torch.ones(batch_size, device=latents.device)
        latents_base = torch.zeros_like(noisy_samples)
        return self.model(noisy_samples, sigmas, latents.to(INFERENCE_DTYPE), latents_base)

    def get_name(self) -> str:
        return RUN_NAME
