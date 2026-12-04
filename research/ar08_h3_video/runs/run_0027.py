import math
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from interface import Upscaler

RUN_NAME = "run_0027"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIRECTORY = REPOSITORY_ROOT / "data" / "training" / "h3video_vk50k_5k"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "outputs" / "research" / "ar08_h3_video" / RUN_NAME / "checkpoints"
TENSORBOARD_DIRECTORY = REPOSITORY_ROOT / "outputs" / "research" / "ar08_h3_video" / RUN_NAME / "tensorboard"
MODEL_FILE_NAME = "model.safetensors"

DEVICE = "cuda"
SEED = 0
LATENT_CHANNELS = 24
SOURCE_KEY = "full_256_22"
TARGET_KEY = "full_512_39"
SOURCE_PIXEL_FRAMES = 22
TARGET_PIXEL_FRAMES = 39
SOURCE_FRAME_STEP = 2  # input frames are every second output frame (12 fps -> 24 fps)

# H3 video VAE frame structure: 17-frame encoder chunks, the first latent of a chunk covers 1 frame, the next four
# cover 4 frames each; the last 3 latents of the sequence are dropped (5 + 17n frames -> 2 + 5n latents).
H3_CHUNK_FRAMES = 17
H3_LATENTS_PER_CHUNK = 5
H3_TOKEN_DROP = 3

# Architecture: plain window transformer on the full resolution latent grid with frames folded into the batch (AR2 /
# AR3 recipe + AR4 package): DiT adaLN-zero blocks, 8x8 windows with axial RoPE, mask-free shifted windows (cyclic roll),
# QK-norm, RMS normed condition, GELU MLP (4D) with a depthwise 3x3 conv on the hidden, causal gated depthwise temporal
# convolution (kernel 2) in every block (AR2), learned source path (2D residual blocks per source frame, pixel shuffle 2x,
# time interpolation to the target latent times with a learned correction), chunk phase embedding of target latents.
TRANSFORMER_WIDTH = 384
TRANSFORMER_DEPTH = 12
TRANSFORMER_HEAD_DIM = 64
MLP_HIDDEN = 4 * TRANSFORMER_WIDTH
SOURCE_ENCODER_BLOCKS = 2
CONDITION_DIM = 512
FREQUENCY_DIM = 256
MAX_NORM_GROUPS = 32
SIGMA_SCALE = 1000.0
WINDOW_SIZE = 16
ROPE_BASE = 100.0
# Temporal layer of every block: "convolution" (gated depthwise over TEMPORAL_OFFSETS; (-1, 0) = causal AR2 layer),
# "window_attention" (window cross attention to frames t + o), "halo_attention" (cross attention to the window + HALO
# region of frames t + o). SPATIOTEMPORAL_EVERY > 0 adds a full 3D window attention (all frames) to every N-th block.
TEMPORAL_MODE = "convolution"
TEMPORAL_OFFSETS = (-1, 0, 1)
HALO = 4
SPATIOTEMPORAL_EVERY = 4
# Frame mask of the 3D window attention: "none" (all frames), "causal" (frames <= t), "band" (|dt| <= TEMPORAL_BAND).
SPATIOTEMPORAL_MASK = "none"
TEMPORAL_BAND = 2
# Tiny VAE (taeh3) training data (question 6): probability of a tiny-latent pair per sample; with TINY_UNTIL set, tiny
# latents are used for every sample before that fraction of the training time and full latents after it.
# VAE_CONDITION adds a learned VAE-type embedding (0 full, 1 tiny) to the condition; inference uses full.
TINY_FRACTION = 0.0
TINY_UNTIL = 0.5
VAE_CONDITION = False
# Window of the 3D attention layers (the 2D window attention uses WINDOW_SIZE).
ST_WINDOW_SIZE = 8
# Question 4: random crop + replicate padding at the bottom / right during training (probability per sample, 1..PAD_MAX
# source tokens per axis, fixed tensor shapes; loss only on the valid region, flow target 0 in the padded region).
# PAD_MASK excludes padded tokens as attention keys and zeroes them before the 3x3 convolutions (training and inference).
PAD_PROBABILITY = 0.5
PAD_MAX = 7
PAD_MASK = False
# Extra loss on the 2x2 average pooled velocity error (low frequency / color consistency).
LOWPASS_LOSS_WEIGHT = 0.0
# Zero initialized 3x3x3 convolution block over the source frames in the source encoder (learned source motion).
SOURCE_TEMPORAL_BLOCK = False

# The flow runs on r = (x - aligned(source) - RESIDUAL_MEAN) / RESIDUAL_STD per channel; aligned = linear interpolation
# between the two source latents around each target latent time (time centers of the H3 frame groups) + bilinear 2x.
# Statistics of h3video_vk50k_5k, full VAE (dev/ar08_h3_video/scripts/residual_statistics.py).
RESIDUAL_MEAN = (0.0812, 0.2100, 0.0084, -0.0765, -0.2339, 0.4261, -0.1982, -0.1453, 0.1933, -0.0036, -0.2269, 0.1653, 0.2424, 0.0053, -0.4133, -0.3694, 0.2517, 0.2738, 0.3706, 0.0645, 0.5044, -0.0211, 0.4012, -0.3372)
RESIDUAL_STD = (0.4152, 0.4947, 0.3805, 0.3218, 0.4494, 0.4168, 0.6577, 0.4873, 0.6400, 0.3322, 0.5313, 0.5882, 0.7035, 0.6350, 0.8754, 0.8820, 0.8373, 0.7010, 0.8035, 0.7479, 0.7177, 0.6524, 0.8969, 0.7342)

TRAINING_TIME_SECONDS = 60 * 60
CHECKPOINT_FRACTIONS = (0.25, 0.5, 0.75)
SMOKE_STEPS = 3
BATCH_SIZE = 4
NUM_WORKERS = 6
PREFETCH_FACTOR = 4
LEARNING_RATE = 1.7e-3
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 1000
DECAY_FRACTION = 0.5
GRADIENT_CLIP_NORM = 1.0
TRAINING_SIGMA_SHIFT = 1.0
LOG_INTERVAL_STEPS = 100
TRAINING_DTYPE = torch.bfloat16
TRAINING_COMPILE_MODE = "max-autotune-no-cudagraphs"

NUM_SAMPLING_STEPS = 30
SAMPLING_SIGMA_SHIFT = 2.0
INITIAL_NOISE_SCALE = 1.0
INFERENCE_SEED = 0
INFERENCE_DTYPE = torch.bfloat16


def latent_time_centers(num_pixel_frames: int, frame_step: float) -> list[float]:
    """
    Mean time of the pixel frames each H3 latent covers (frames past the end are the repeated last frame).

    returns:
        centers: 2 + 5n values for num_pixel_frames = 5 + 17n, in units of output frames (frame index * frame_step)
    """
    num_chunks = math.ceil(num_pixel_frames / H3_CHUNK_FRAMES)
    centers = []
    for chunk in range(num_chunks):
        start = chunk * H3_CHUNK_FRAMES
        groups = [[start]] + [list(range(start + 1 + 4 * group, start + 5 + 4 * group)) for group in range(4)]
        for frames in groups:
            centers.append(float(np.mean([min(frame, num_pixel_frames - 1) for frame in frames])) * frame_step)
    return centers[: len(centers) - H3_TOKEN_DROP]


def pixel_frames_of(num_latent_frames: int) -> int:
    return 5 + H3_CHUNK_FRAMES * ((num_latent_frames - 2) // H3_LATENTS_PER_CHUNK)


def temporal_interpolation(source_frames: int, target_frames: int) -> tuple[list[int], list[int], list[float]]:
    """
    For every target latent: the source latents before / after its time and the linear weight of the second one.
    Source pixel frame f is at output time SOURCE_FRAME_STEP * f.

    returns:
        first_indices, second_indices, second_weights: [target_frames] each
    """
    source_times = latent_time_centers(pixel_frames_of(source_frames), SOURCE_FRAME_STEP)
    target_times = latent_time_centers(pixel_frames_of(target_frames), 1.0)
    first_indices, second_indices, weights = [], [], []
    for time_value in target_times:
        second = next((index for index, source_time in enumerate(source_times) if source_time >= time_value), len(source_times) - 1)
        first = max(0, second - 1) if source_times[second] > time_value else second
        span = source_times[second] - source_times[first]
        weight = 0.0 if span == 0 else (time_value - source_times[first]) / span
        first_indices.append(first)
        second_indices.append(second)
        weights.append(min(max(weight, 0.0), 1.0))
    return first_indices, second_indices, weights


def chunk_phases(target_frames: int) -> list[int]:
    """
    returns:
        phase of each target latent inside its H3 encoder chunk (0 = the single-frame latent), [target_frames]
    """
    return [index % H3_LATENTS_PER_CHUNK for index in range(target_frames)]


class LatentPairDataset(Dataset):
    """
    Infinite stream of (target, source) latent pairs drawn uniformly from the training clips; deterministic per index.
    """

    def __init__(self) -> None:
        self.paths = sorted(DATASET_DIRECTORY.glob("*.safetensors"))

    def __len__(self) -> int:
        return 1_000_000_000

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        returns:
            latents_target: [24, 12, 32, 32], latents_source: [24, 7, 16, 16] (full VAE), then the same for the tiny
            VAE, dtype: torch.float32
        """
        random_generator = np.random.default_rng([SEED, index])
        tensors = load_file(str(self.paths[int(random_generator.integers(0, len(self.paths)))]))
        return (
            tensors[TARGET_KEY].float(),
            tensors[SOURCE_KEY].float(),
            tensors[TARGET_KEY.replace("full", "tiny")].float(),
            tensors[SOURCE_KEY.replace("full", "tiny")].float(),
        )


def iterate_batches(data_loader: DataLoader) -> Iterator[tuple[torch.Tensor, ...]]:
    while True:
        yield from data_loader


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """
    args:
        sigmas: [...], values: [0...1], 1 is pure noise
    returns:
        shifted_sigmas: [...], moved towards noise for shift > 1 (SD3)
    """
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


def sample_training_sigmas(batch_size: int, device: str) -> torch.Tensor:
    """
    returns:
        sigmas: [B], logit-normal, shifted
    """
    return shift_sigmas(torch.sigmoid(torch.randn(batch_size, device=device)), TRAINING_SIGMA_SHIFT)


def resample_time(features: torch.Tensor, target_frames: int) -> torch.Tensor:
    """
    Linear interpolation between the source latents around each target latent time.

    args:
        features: [B, C, T_source, H, W]
    returns:
        features: [B, C, T_target, H, W]
    """
    first, second, weights = temporal_interpolation(features.shape[2], target_frames)
    weight = torch.tensor(weights, device=features.device, dtype=features.dtype)[None, None, :, None, None]
    return features[:, :, first] * (1 - weight) + features[:, :, second] * weight


def align_source(latents_source: torch.Tensor, target_frames: int) -> torch.Tensor:
    """
    args:
        latents_source: [B, C, T_source, h, w]
    returns:
        latents_aligned: [B, C, T_target, 2h, 2w]
    """
    resampled = resample_time(latents_source, target_frames)
    batch_size, channels, frames, height, width = resampled.shape
    folded = resampled.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width)
    upsampled = functional.interpolate(folded, scale_factor=2, mode="bilinear", align_corners=False)
    return upsampled.reshape(batch_size, frames, channels, 2 * height, 2 * width).permute(0, 2, 1, 3, 4)


def pad_source(latents: torch.Tensor) -> torch.Tensor:
    """
    Replicate padding at the bottom / right so that the 2x output grid is divisible by WINDOW_SIZE (production
    behaviour of the released upscalers; the output is cropped back).

    args:
        latents: [B, C, T, h, w]
    returns:
        latents: [B, C, T, h', w'], 2h' and 2w' divisible by WINDOW_SIZE
    """
    multiple = max(WINDOW_SIZE, ST_WINDOW_SIZE) // 2
    pad_height = (-latents.shape[-2]) % multiple
    pad_width = (-latents.shape[-1]) % multiple
    if pad_height == 0 and pad_width == 0:
        return latents
    return functional.pad(latents, (0, pad_width, 0, pad_height, 0, 0), mode="replicate")


def crop_and_pad(latents_source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Question 4 training augmentation: with PAD_PROBABILITY per sample, keep the top-left (h - p_h) x (w - p_w) source
    tokens (p in 0...PAD_MAX per axis, not both 0) and replicate-pad back to h x w (inference padding), so the model sees
    padded borders. Tensor shapes are unchanged.

    args:
        latents_source: [B, C, T, h, w]
    returns:
        latents_source: [B, C, T, h, w], valid: [B, 2h, 2w] bool (False = target tokens that come from padding)
    """
    batch_size, _, _, height, width = latents_source.shape
    valid = torch.ones(batch_size, 2 * height, 2 * width, dtype=torch.bool, device=latents_source.device)
    if PAD_PROBABILITY <= 0:
        return latents_source, valid
    latents_source = latents_source.clone()
    for index in range(batch_size):
        if np.random.random() >= PAD_PROBABILITY:
            continue
        pad_height, pad_width = 0, 0
        while pad_height == 0 and pad_width == 0:
            pad_height, pad_width = np.random.randint(0, PAD_MAX + 1, size=2)
        rows = torch.arange(height, device=latents_source.device).clamp(max=height - 1 - pad_height)
        columns = torch.arange(width, device=latents_source.device).clamp(max=width - 1 - pad_width)
        latents_source[index] = latents_source[index][:, :, rows][:, :, :, columns]
        valid[index, 2 * (height - pad_height) :] = False
        valid[index, :, 2 * (width - pad_width) :] = False
    return latents_source, valid


def residual_tensor(values: tuple[float, ...], device: torch.device | str) -> torch.Tensor:
    return torch.tensor(values, device=device, dtype=torch.float32)[None, :, None, None, None]


def to_flow_space(latents_target: torch.Tensor, latents_source: torch.Tensor) -> torch.Tensor:
    aligned = align_source(latents_source, latents_target.shape[2])
    device = latents_target.device
    return (latents_target - aligned - residual_tensor(RESIDUAL_MEAN, device)) / residual_tensor(RESIDUAL_STD, device)


def from_flow_space(samples: torch.Tensor, latents_source: torch.Tensor) -> torch.Tensor:
    aligned = align_source(latents_source, samples.shape[2])
    device = samples.device
    return aligned + residual_tensor(RESIDUAL_MEAN, device) + residual_tensor(RESIDUAL_STD, device) * samples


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
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(half_dim, device=values.device, dtype=torch.float32) / half_dim)
    angles = values.float()[:, None] * scale * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ConditioningEncoder(nn.Module):
    """
    MLP embedding of the noise level, RMS normalized.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sigma_projection = nn.Sequential(nn.Linear(FREQUENCY_DIM, CONDITION_DIM), nn.SiLU(), nn.Linear(CONDITION_DIM, CONDITION_DIM))
        self.vae_embedding = nn.Embedding(2, CONDITION_DIM) if VAE_CONDITION else None
        if self.vae_embedding is not None:
            nn.init.zeros_(self.vae_embedding.weight)

    def forward(self, sigmas: torch.Tensor, vae_types: torch.Tensor | None = None) -> torch.Tensor:
        """
        args:
            sigmas: [B]
            vae_types: [B] long (0 full, 1 tiny) or None (full)
        returns:
            condition: [B, CONDITION_DIM]
        """
        weight_dtype = self.sigma_projection[0].weight.dtype
        condition = self.sigma_projection(sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype))
        if self.vae_embedding is not None:
            if vae_types is None:
                vae_types = torch.zeros(sigmas.shape[0], dtype=torch.long, device=sigmas.device)
            condition = condition + self.vae_embedding(vae_types).to(condition.dtype)
        return functional.rms_norm(condition, (condition.shape[-1],))


class PlainResidualBlock(nn.Module):
    """
    Unconditioned residual block of the source encoder, last convolution zero initialized.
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
    Learned upsampling of the source latents: residual blocks per source frame, pixel shuffle 2x, linear resampling to
    the target latent times plus a zero initialized correction from the two source frames around each target time.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(LATENT_CHANNELS, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(channels) for _ in range(SOURCE_ENCODER_BLOCKS)))
        self.upsample_norm = make_group_norm(channels)
        self.upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.temporal_correction = nn.Conv2d(2 * channels, channels, 1)
        nn.init.zeros_(self.temporal_correction.weight)
        nn.init.zeros_(self.temporal_correction.bias)
        self.output = nn.Conv2d(channels, channels, 1)
        self.temporal_norm = make_group_norm(channels) if SOURCE_TEMPORAL_BLOCK else None
        self.temporal_block = nn.Conv3d(channels, channels, 3, padding=1) if SOURCE_TEMPORAL_BLOCK else None
        if self.temporal_block is not None:
            nn.init.zeros_(self.temporal_block.weight)
            nn.init.zeros_(self.temporal_block.bias)

    def forward(self, latents_source: torch.Tensor, target_frames: int) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, T_source, h, w]
        returns:
            features: [B * T_target, D, 2h, 2w]
        """
        batch_size, channels, source_frames, height, width = latents_source.shape
        folded = latents_source.permute(0, 2, 1, 3, 4).reshape(batch_size * source_frames, channels, height, width)
        features = self.blocks(self.input_conv(folded))
        if self.temporal_block is not None:
            dim = features.shape[1]
            volume = features.reshape(batch_size, source_frames, dim, height, width).permute(0, 2, 1, 3, 4)
            volume = volume + self.temporal_block(functional.silu(self.temporal_norm(volume)))
            features = volume.permute(0, 2, 1, 3, 4).reshape(batch_size * source_frames, dim, height, width)
        features = functional.pixel_shuffle(self.upsample(functional.silu(self.upsample_norm(features))), 2)
        dim = features.shape[1]
        features = features.reshape(batch_size, source_frames, dim, 2 * height, 2 * width).permute(0, 2, 1, 3, 4)
        first, second, _ = temporal_interpolation(source_frames, target_frames)
        interpolated = resample_time(features, target_frames)  # [B, D, T_target, 2h, 2w]
        pair = torch.cat([features[:, :, first], features[:, :, second]], dim=1)  # [B, 2D, T_target, 2h, 2w]
        pair = pair.permute(0, 2, 1, 3, 4).reshape(batch_size * target_frames, 2 * dim, 2 * height, 2 * width)
        interpolated = interpolated.permute(0, 2, 1, 3, 4).reshape(batch_size * target_frames, dim, 2 * height, 2 * width)
        return self.output(interpolated + self.temporal_correction(pair))


def window_partition(tokens: torch.Tensor, window: int = WINDOW_SIZE) -> torch.Tensor:
    """
    args:
        tokens: [N, H, W, D]
    returns:
        windows: [N, windows, window * window, D]
    """
    count, height, width, dim = tokens.shape
    rows, columns = height // window, width // window
    tokens = tokens.reshape(count, rows, window, columns, window, dim).permute(0, 1, 3, 2, 4, 5)
    return tokens.reshape(count, rows * columns, window * window, dim)


def window_merge(windows: torch.Tensor, height: int, width: int, window: int = WINDOW_SIZE) -> torch.Tensor:
    """
    args:
        windows: [N, windows, window * window, D]
    returns:
        tokens: [N, H, W, D]
    """
    count, _, _, dim = windows.shape
    rows, columns = height // window, width // window
    windows = windows.reshape(count, rows, columns, window, window, dim).permute(0, 1, 3, 2, 4, 5)
    return windows.reshape(count, height, width, dim)


def axial_rope_tables(coordinates: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Axial rotary tables: the head_dim / 2 rotation pairs are split equally between the coordinate axes (the remainder
    is not rotated).

    args:
        coordinates: [L, A], float
    returns:
        cosine, sine: [L, head_dim / 2]
    """
    pairs = head_dim // 2
    axes = coordinates.shape[1]
    per_axis = pairs // axes
    frequencies = ROPE_BASE ** (-torch.arange(per_axis, dtype=torch.float32) / per_axis)
    angles = torch.cat([coordinates[:, axis : axis + 1] * frequencies[None] for axis in range(axes)], dim=1)
    angles = functional.pad(angles, (0, pairs - angles.shape[1]))
    return angles.cos(), angles.sin()


def apply_rope(features: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    """
    args:
        features: [N, heads, L, Dh]
        cosine, sine: [L, Dh / 2]
    returns:
        features: [N, heads, L, Dh]
    """
    cosine = cosine.to(features.dtype)
    sine = sine.to(features.dtype)
    even, odd = features[..., 0::2], features[..., 1::2]
    return torch.stack([even * cosine - odd * sine, even * sine + odd * cosine], dim=-1).flatten(-2)


def window_grid(size: int) -> torch.Tensor:
    """
    returns:
        coordinates: [size * size, 2] (row, column), float
    """
    return torch.stack(torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij"), dim=-1).reshape(-1, 2).float()


def frame_indices(num_frames: int, offset: int, device: torch.device) -> torch.Tensor:
    """
    returns:
        indices: [T], t + offset clamped to the clip (edge frames are repeated)
    """
    return (torch.arange(num_frames, device=device) + offset).clamp(0, num_frames - 1)


class TemporalConvolution(nn.Module):
    """
    Gated depthwise temporal convolution over TEMPORAL_OFFSETS (zero padding): out_t = W_o (silu(g_t) * sum_o w_o v_{t+o}).
    (-1, 0) is the causal AR2 layer, (-1, 0, 1) the bidirectional one.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.input = nn.Linear(dim, 2 * dim)
        self.weight = nn.Parameter(torch.zeros(len(TEMPORAL_OFFSETS), dim))
        with torch.no_grad():
            for index, offset in enumerate(TEMPORAL_OFFSETS):
                self.weight[index].fill_(1.0) if offset == 0 else self.weight[index].normal_(0.0, 0.5)
        self.output = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, num_frames: int, shift: int) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
        returns:
            mixed: [B * T, H, W, D]
        """
        count, height, width, dim = tokens.shape
        gate, value = self.input(tokens).reshape(count // num_frames, num_frames, height, width, 2 * dim).chunk(2, dim=-1)
        before = max(0, -min(TEMPORAL_OFFSETS))
        after = max(0, max(TEMPORAL_OFFSETS))
        padded = functional.pad(value, (0, 0, 0, 0, 0, 0, before, after))
        mixed = sum(
            self.weight[index] * padded[:, before + offset : before + offset + num_frames]
            for index, offset in enumerate(TEMPORAL_OFFSETS)
        )
        return self.output((functional.silu(gate) * mixed).reshape(count, height, width, dim))


class TemporalWindowAttention(nn.Module):
    """
    Window cross attention over frames: queries of a (shifted) WINDOW_SIZE window of frame t attend to the same window
    of frames t + o, o in TEMPORAL_OFFSETS (edge frames repeated), 3-axis RoPE (frame offset, row, column), QK-norm.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.heads = dim // TRANSFORMER_HEAD_DIM
        self.query = nn.Linear(dim, dim)
        self.key_value = nn.Linear(dim, 2 * dim)
        self.output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        self.key_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        grid = window_grid(WINDOW_SIZE)
        query_cos, query_sin = axial_rope_tables(functional.pad(grid, (1, 0)), TRANSFORMER_HEAD_DIM)
        key_coordinates = torch.cat([functional.pad(grid, (1, 0), value=float(offset)) for offset in TEMPORAL_OFFSETS])
        key_cos, key_sin = axial_rope_tables(key_coordinates, TRANSFORMER_HEAD_DIM)
        for name, table in (("query_cos", query_cos), ("query_sin", query_sin), ("key_cos", key_cos), ("key_sin", key_sin)):
            self.register_buffer(name, table, persistent=False)

    def forward(self, tokens: torch.Tensor, num_frames: int, shift: int) -> torch.Tensor:
        count, height, width, dim = tokens.shape
        batch_size = count // num_frames
        if shift:
            tokens = torch.roll(tokens, (-shift, -shift), dims=(1, 2))
        query = window_partition(self.query(tokens))  # [B * T, windows, t, D]
        key_value = window_partition(self.key_value(tokens)).reshape(batch_size, num_frames, -1, WINDOW_SIZE**2, 2 * dim)
        gathered = torch.cat([key_value[:, frame_indices(num_frames, offset, tokens.device)] for offset in TEMPORAL_OFFSETS], dim=3)
        num_windows = query.shape[1]
        query = query.reshape(count * num_windows, WINDOW_SIZE**2, self.heads, TRANSFORMER_HEAD_DIM).transpose(1, 2)
        key, value = gathered.reshape(count * num_windows, -1, 2, self.heads, TRANSFORMER_HEAD_DIM).permute(2, 0, 3, 1, 4)
        query = apply_rope(self.query_norm(query), self.query_cos, self.query_sin)
        key = apply_rope(self.key_norm(key), self.key_cos, self.key_sin)
        attended = functional.scaled_dot_product_attention(query, key, value)  # [N, heads, t, Dh]
        attended = attended.transpose(1, 2).reshape(count, num_windows, WINDOW_SIZE**2, dim)
        attended = window_merge(self.output(attended), height, width)
        if shift:
            attended = torch.roll(attended, (shift, shift), dims=(1, 2))
        return attended


class HaloCrossAttention(nn.Module):
    """
    Cross attention with a spatial halo for fast motion: queries of a WINDOW_SIZE window of frame t attend to the
    (WINDOW_SIZE + 2 HALO) region around it in frames t + o, o in TEMPORAL_OFFSETS (edge frames repeated, replicate
    padding at the frame borders), 3-axis RoPE, QK-norm. Not shifted (the halo already overlaps the windows).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.heads = dim // TRANSFORMER_HEAD_DIM
        self.query = nn.Linear(dim, dim)
        self.key_value = nn.Linear(dim, 2 * dim)
        self.output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        self.key_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        region = WINDOW_SIZE + 2 * HALO
        query_cos, query_sin = axial_rope_tables(functional.pad(window_grid(WINDOW_SIZE) + HALO, (1, 0)), TRANSFORMER_HEAD_DIM)
        key_coordinates = torch.cat([functional.pad(window_grid(region), (1, 0), value=float(offset)) for offset in TEMPORAL_OFFSETS])
        key_cos, key_sin = axial_rope_tables(key_coordinates, TRANSFORMER_HEAD_DIM)
        for name, table in (("query_cos", query_cos), ("query_sin", query_sin), ("key_cos", key_cos), ("key_sin", key_sin)):
            self.register_buffer(name, table, persistent=False)

    def forward(self, tokens: torch.Tensor, num_frames: int, shift: int) -> torch.Tensor:
        count, height, width, dim = tokens.shape
        batch_size = count // num_frames
        region = WINDOW_SIZE + 2 * HALO
        query = window_partition(self.query(tokens))  # [B * T, windows, t, D]
        num_windows = query.shape[1]
        key_value = self.key_value(tokens).permute(0, 3, 1, 2)  # [B * T, 2D, H, W]
        key_value = functional.pad(key_value, (HALO, HALO, HALO, HALO), mode="replicate")
        regions = key_value.unfold(2, region, WINDOW_SIZE).unfold(3, region, WINDOW_SIZE)  # [B * T, 2D, rows, cols, r, r]
        regions = regions.permute(0, 2, 3, 4, 5, 1).reshape(batch_size, num_frames, num_windows, region * region, 2 * dim)
        gathered = torch.cat([regions[:, frame_indices(num_frames, offset, tokens.device)] for offset in TEMPORAL_OFFSETS], dim=3)
        query = query.reshape(count * num_windows, WINDOW_SIZE**2, self.heads, TRANSFORMER_HEAD_DIM).transpose(1, 2)
        key, value = gathered.reshape(count * num_windows, -1, 2, self.heads, TRANSFORMER_HEAD_DIM).permute(2, 0, 3, 1, 4)
        query = apply_rope(self.query_norm(query), self.query_cos, self.query_sin)
        key = apply_rope(self.key_norm(key), self.key_cos, self.key_sin)
        attended = functional.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(count, num_windows, WINDOW_SIZE**2, dim)
        return window_merge(self.output(attended), height, width)


def key_mask(valid: torch.Tensor, shift: int, window: int) -> torch.Tensor:
    """
    args:
        valid: [N, H, W] bool (False = padded token)
    returns:
        mask: [N, windows, window * window] bool, rolled like the tokens; a window without valid tokens keeps all keys
    """
    if shift:
        valid = torch.roll(valid, (-shift, -shift), dims=(1, 2))
    mask = window_partition(valid[..., None], window)[..., 0]
    return mask | ~mask.any(dim=-1, keepdim=True)


def frame_mask(num_frames: int, tokens_per_frame: int, device: torch.device) -> torch.Tensor | None:
    """
    returns:
        mask: [T * t, T * t] bool (True = attend), frame-major token order, or None (SPATIOTEMPORAL_MASK "none")
    """
    if SPATIOTEMPORAL_MASK == "none":
        return None
    frames = torch.arange(num_frames, device=device).repeat_interleave(tokens_per_frame)
    difference = frames[None, :] - frames[:, None]  # key frame - query frame
    if SPATIOTEMPORAL_MASK == "causal":
        return difference <= 0
    if SPATIOTEMPORAL_MASK == "band":
        return difference.abs() <= TEMPORAL_BAND
    raise ValueError(SPATIOTEMPORAL_MASK)


class SpatiotemporalWindowAttention(nn.Module):
    """
    Full 3D window attention: a (shifted) WINDOW_SIZE window over all frames of the clip (bidirectional), 3-axis RoPE
    (frame, row, column), QK-norm.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.heads = dim // TRANSFORMER_HEAD_DIM
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        self.key_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)

    def forward(self, tokens: torch.Tensor, num_frames: int, shift: int, valid: torch.Tensor | None = None) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
            shift: nonzero for shifted blocks (the 3D layer shifts by ST_WINDOW_SIZE / 2)
            valid: [B * T, H, W] bool or None
        """
        window = ST_WINDOW_SIZE
        shift = window // 2 if shift else 0
        count, height, width, dim = tokens.shape
        batch_size = count // num_frames
        if shift:
            tokens = torch.roll(tokens, (-shift, -shift), dims=(1, 2))
        windows = window_partition(self.qkv(tokens), window)  # [B * T, windows, t, 3D]
        num_windows = windows.shape[1]
        windows = windows.reshape(batch_size, num_frames, num_windows, window**2, 3 * dim).transpose(1, 2)
        qkv = windows.reshape(batch_size * num_windows, num_frames * window**2, 3, self.heads, TRANSFORMER_HEAD_DIM)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        grid = window_grid(window).to(tokens.device)
        coordinates = torch.cat([functional.pad(grid, (1, 0), value=float(frame)) for frame in range(num_frames)])
        cosine, sine = axial_rope_tables(coordinates.cpu(), TRANSFORMER_HEAD_DIM)
        cosine, sine = cosine.to(tokens.device), sine.to(tokens.device)
        query = apply_rope(self.query_norm(query), cosine, sine)
        key = apply_rope(self.key_norm(key), cosine, sine)
        mask = frame_mask(num_frames, window**2, tokens.device)
        if valid is not None:
            keys = key_mask(valid.reshape(batch_size, num_frames, height, width)[:, 0], shift, window)  # [B, windows, t]
            keys = keys.repeat(1, 1, num_frames).reshape(batch_size * num_windows, 1, 1, num_frames * window**2)
            mask = keys if mask is None else keys & mask
        attended = functional.scaled_dot_product_attention(query, key, value, attn_mask=mask)  # [B * windows, heads, T * t, Dh]
        attended = attended.transpose(1, 2).reshape(batch_size, num_windows, num_frames, window**2, dim)
        attended = attended.transpose(1, 2).reshape(count, num_windows, window**2, dim)
        attended = window_merge(self.output(attended), height, width, window)
        if shift:
            attended = torch.roll(attended, (shift, shift), dims=(1, 2))
        return attended


TEMPORAL_LAYERS = {
    "convolution": TemporalConvolution,
    "window_attention": TemporalWindowAttention,
    "halo_attention": HaloCrossAttention,
}


class TransformerBlock(nn.Module):
    """
    DiT block with adaLN-zero: (shifted, mask-free) window self-attention with axial RoPE and QK-norm, a temporal layer
    (TEMPORAL_MODE), optionally a full spatiotemporal window attention layer, GELU MLP with a depthwise 3x3 convolution.
    """

    def __init__(self, dim: int, shift: bool, spatiotemporal: bool) -> None:
        super().__init__()
        self.heads = dim // TRANSFORMER_HEAD_DIM
        self.shift = WINDOW_SIZE // 2 if shift else 0
        self.num_sublayers = 4 if spatiotemporal else 3
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(CONDITION_DIM, 3 * self.num_sublayers * dim))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        self.key_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        cosine, sine = axial_rope_tables(window_grid(WINDOW_SIZE), TRANSFORMER_HEAD_DIM)
        self.register_buffer("rope_cos", cosine, persistent=False)
        self.register_buffer("rope_sin", sine, persistent=False)
        self.temporal = TEMPORAL_LAYERS[TEMPORAL_MODE](dim)
        self.spatiotemporal = SpatiotemporalWindowAttention(dim) if spatiotemporal else None
        self.feed_forward_input = nn.Linear(dim, MLP_HIDDEN)
        self.feed_forward_conv = nn.Conv2d(MLP_HIDDEN, MLP_HIDDEN, 3, padding=1, groups=MLP_HIDDEN)
        self.feed_forward_output = nn.Linear(MLP_HIDDEN, dim)

    def _attention(self, tokens: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        """
        args:
            tokens: [N, H, W, D]
            valid: [N, H, W] bool or None
        returns:
            attended: [N, H, W, D]
        """
        count, height, width, dim = tokens.shape
        if self.shift:
            tokens = torch.roll(tokens, (-self.shift, -self.shift), dims=(1, 2))
        windows = window_partition(self.qkv(tokens))
        num_windows, window_tokens = windows.shape[1], windows.shape[2]
        qkv = windows.reshape(count * num_windows, window_tokens, 3, self.heads, TRANSFORMER_HEAD_DIM).permute(2, 0, 3, 1, 4)
        query = apply_rope(self.query_norm(qkv[0]), self.rope_cos, self.rope_sin)
        key = apply_rope(self.key_norm(qkv[1]), self.rope_cos, self.rope_sin)
        mask = None
        if valid is not None:
            mask = key_mask(valid, self.shift, WINDOW_SIZE).reshape(count * num_windows, 1, 1, window_tokens)
        attended = functional.scaled_dot_product_attention(query, key, qkv[2], attn_mask=mask)
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        attended = window_merge(self.attention_output(attended), height, width)
        if self.shift:
            attended = torch.roll(attended, (self.shift, self.shift), dims=(1, 2))
        return attended

    def _feed_forward(self, tokens: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.feed_forward_input(tokens)
        if valid is not None:
            hidden = hidden * valid[..., None].to(hidden.dtype)
        hidden = hidden.permute(0, 3, 1, 2)
        hidden = self.feed_forward_conv(hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor, num_frames: int, valid: torch.Tensor | None = None) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
            condition: [B * T, CONDITION_DIM]
            valid: [B * T, H, W] bool (False = padded token) or None
        returns:
            tokens: [B * T, H, W, D]
        """
        modulation = self.modulation(condition)[:, None, None, :].chunk(3 * self.num_sublayers, dim=-1)
        shift_a, scale_a, gate_a, shift_t, scale_t, gate_t, shift_f, scale_f, gate_f = modulation[:9]
        tokens = tokens + gate_a * self._attention(self.norm(tokens) * (1 + scale_a) + shift_a, valid)
        tokens = tokens + gate_t * self.temporal(self.norm(tokens) * (1 + scale_t) + shift_t, num_frames, self.shift)
        if self.spatiotemporal is not None:
            shift_s, scale_s, gate_s = modulation[9:]
            normed = self.norm(tokens) * (1 + scale_s) + shift_s
            tokens = tokens + gate_s * self.spatiotemporal(normed, num_frames, self.shift, valid)
        return tokens + gate_f * self._feed_forward(self.norm(tokens) * (1 + scale_f) + shift_f, valid)


class UpscalerWindowTransformer(nn.Module):
    """
    Window transformer on the full resolution target latent grid (frames folded into the batch): 3x3 convolution stem
    on [noisy sample, aligned source] + learned source path + chunk phase embedding; TRANSFORMER_DEPTH blocks
    alternating regular and shifted windows; adaLN output layer, zero initialized velocity head.
    """

    def __init__(self) -> None:
        super().__init__()
        dim = TRANSFORMER_WIDTH
        self.conditioning = ConditioningEncoder()
        self.phase_embedding = nn.Embedding(H3_LATENTS_PER_CHUNK, dim)
        nn.init.normal_(self.phase_embedding.weight, std=0.02)
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(dim)
        self.blocks = nn.ModuleList(
            TransformerBlock(
                dim,
                shift=index % 2 == 1,
                spatiotemporal=SPATIOTEMPORAL_EVERY > 0 and index % SPATIOTEMPORAL_EVERY == SPATIOTEMPORAL_EVERY - 1,
            )
            for index in range(TRANSFORMER_DEPTH)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(CONDITION_DIM, 2 * dim))
        nn.init.zeros_(self.output_modulation[1].weight)
        nn.init.zeros_(self.output_modulation[1].bias)
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, LATENT_CHANNELS)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        noisy_samples: torch.Tensor,
        sigmas: torch.Tensor,
        latents_source: torch.Tensor,
        vae_types: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            noisy_samples: [B, C, T, H, W] (flow space)
            sigmas: [B], values: [0...1], 1 is pure noise
            latents_source: [B, C, T_source, H / 2, W / 2]
            vae_types: [B] long (0 full, 1 tiny) or None (full); used only with VAE_CONDITION
            valid: [B, H, W] bool (False = padded token) or None; used only with PAD_MASK
        returns:
            velocity: [B, C, T, H, W]
        """
        batch_size, channels, num_frames, height, width = noisy_samples.shape
        condition = self.conditioning(sigmas, vae_types).repeat_interleave(num_frames, dim=0)  # [B * T, D_c]
        latents_source = latents_source.to(noisy_samples.dtype)
        stacked = torch.cat([noisy_samples, align_source(latents_source, num_frames)], dim=1)  # [B, 2C, T, H, W]
        folded = stacked.permute(0, 2, 1, 3, 4).reshape(batch_size * num_frames, 2 * channels, height, width)
        if valid is not None:
            valid = valid.repeat_interleave(num_frames, dim=0)  # [B * T, H, W]
            folded = folded * valid[:, None].to(folded.dtype)
        features = self.input_conv(folded) + self.source_encoder(latents_source, num_frames)  # [B * T, D, H, W]
        phases = torch.tensor(chunk_phases(num_frames), device=features.device).repeat(batch_size)
        tokens = features.permute(0, 2, 3, 1) + self.phase_embedding(phases).to(features.dtype)[:, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, condition, num_frames, valid)
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        velocity = self.output(self.output_norm(tokens) * (1 + scale) + shift)  # [B * T, H, W, C]
        return velocity.reshape(batch_size, num_frames, height, width, channels).permute(0, 4, 1, 2, 3)


def build_model() -> nn.Module:
    return UpscalerWindowTransformer()


class Run0027Upscaler(Upscaler):
    """
    final candidate F: run_0018 (2D windows 16, 3D windows 8) + padding training (run_0016, up to 7 source tokens) + tiny latents for the first 50% of the time.
    """

    def __init__(self) -> None:
        self.model: nn.Module | None = None

    def _compile_training_shapes(self, model: nn.Module) -> None:
        noisy_samples = torch.randn(BATCH_SIZE, LATENT_CHANNELS, 12, 32, 32, device=DEVICE)
        latents_source = torch.randn(BATCH_SIZE, LATENT_CHANNELS, 7, 16, 16, device=DEVICE)
        with torch.autocast(DEVICE, dtype=TRAINING_DTYPE):
            vae_types = torch.zeros(BATCH_SIZE, dtype=torch.long, device=DEVICE)
            valid = torch.ones(BATCH_SIZE, 32, 32, dtype=torch.bool, device=DEVICE) if PAD_MASK else None
            velocity = model(noisy_samples, torch.rand(BATCH_SIZE, device=DEVICE), latents_source, vae_types, valid)
        velocity.float().square().mean().backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

    def train(self, smoke_mode: bool = False) -> None:
        torch.manual_seed(SEED)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        model = build_model().to(DEVICE)
        forward_model = model if smoke_mode else torch.compile(model, mode=TRAINING_COMPILE_MODE, dynamic=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=ADAM_BETAS, weight_decay=WEIGHT_DECAY, fused=True)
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
        gradient_norm_max = torch.zeros((), device=DEVICE)
        batches = iterate_batches(data_loader)
        training_start_time = time.perf_counter()
        while True:
            elapsed_seconds = time.perf_counter() - training_start_time
            decay_factor = min(1.0, max(0.0, 1.0 - elapsed_seconds / TRAINING_TIME_SECONDS) / DECAY_FRACTION)
            warmup_factor = min(1.0, (step + 1) / WARMUP_STEPS)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = LEARNING_RATE * warmup_factor * decay_factor

            full_target, full_source, tiny_target, tiny_source = (tensor.to(DEVICE, non_blocking=True) for tensor in next(batches))
            tiny_probability = TINY_FRACTION if TINY_UNTIL is None else float(elapsed_seconds < TINY_UNTIL * TRAINING_TIME_SECONDS)
            use_tiny = torch.rand(BATCH_SIZE, device=DEVICE) < tiny_probability
            selector = use_tiny[:, None, None, None, None]
            latents_target = torch.where(selector, tiny_target, full_target)
            latents_source = torch.where(selector, tiny_source, full_source)
            vae_types = use_tiny.long()
            latents_source, valid = crop_and_pad(latents_source)
            flow_target = to_flow_space(latents_target, latents_source) * valid[:, None, None].to(latents_target.dtype)
            noise = torch.randn_like(flow_target)
            sigmas = sample_training_sigmas(flow_target.shape[0], DEVICE)
            blend = sigmas[:, None, None, None, None]
            noisy_samples = (1.0 - blend) * flow_target + blend * noise
            with torch.autocast(DEVICE, dtype=TRAINING_DTYPE):
                velocity = forward_model(noisy_samples, sigmas, latents_source, vae_types, valid if PAD_MASK else None)
            error = velocity.float() - (noise - flow_target)  # [B, C, T, H, W]
            weight = valid[:, None, None].float()
            loss = (error.square() * weight).sum() / (weight.sum() * error.shape[1] * error.shape[2])
            if LOWPASS_LOSS_WEIGHT > 0:
                pooled = functional.avg_pool3d(error, (1, 2, 2))
                loss = loss + LOWPASS_LOSS_WEIGHT * pooled.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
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
                    summary_writer.add_scalar("train/samples", step * BATCH_SIZE, step)
                    summary_writer.add_scalar("train/grad_norm_max", gradient_norm_max.item(), step)
                loss_sum.zero_()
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
        print(f"{RUN_NAME}: saved weights after {step} steps ({step * BATCH_SIZE} samples) to {OUTPUT_DIRECTORY}", flush=True)

    def prepare_to_benchmark(self) -> None:
        model = build_model()
        model.load_state_dict(load_file(str(OUTPUT_DIRECTORY / MODEL_FILE_NAME)))
        self.model = model.to(DEVICE, INFERENCE_DTYPE).eval().requires_grad_(False)

    def compile(self) -> None:
        self.model = torch.compile(self.model, mode="reduce-overhead")

    @torch.no_grad()
    def upscale(self, latents: torch.Tensor, output_frames: int) -> torch.Tensor:
        height, width = latents.shape[-2:]
        padded = pad_source(latents)
        valid = None
        if PAD_MASK:
            valid = torch.zeros(padded.shape[0], 2 * padded.shape[-2], 2 * padded.shape[-1], dtype=torch.bool, device=latents.device)
            valid[:, : 2 * height, : 2 * width] = True
        upscaled = self._upscale_padded(padded, output_frames, valid)
        return upscaled[..., : 2 * height, : 2 * width]

    def _upscale_padded(self, latents: torch.Tensor, output_frames: int, valid: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, channels, _, height, width = latents.shape
        generator = torch.Generator(device=latents.device).manual_seed(INFERENCE_SEED)
        samples = INITIAL_NOISE_SCALE * torch.randn(
            (batch_size, channels, output_frames, 2 * height, 2 * width), generator=generator, device=latents.device
        )
        latents_source = latents.to(INFERENCE_DTYPE)
        sigmas = shift_sigmas(torch.linspace(1.0, 0.0, NUM_SAMPLING_STEPS + 1, device=latents.device), SAMPLING_SIGMA_SHIFT)
        for current_sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
            velocity = self.model(samples.to(INFERENCE_DTYPE), current_sigma.expand(batch_size), latents_source, None, valid)
            samples = samples + (next_sigma - current_sigma) * velocity.float()
        return from_flow_space(samples, latents.float()).to(latents.dtype)

    @torch.no_grad()
    def single_forward(self, latents: torch.Tensor, output_frames: int) -> torch.Tensor:
        latents = pad_source(latents)
        batch_size, channels, _, height, width = latents.shape
        noisy_samples = torch.randn(
            (batch_size, channels, output_frames, 2 * height, 2 * width), device=latents.device, dtype=INFERENCE_DTYPE
        )
        return self.model(noisy_samples, torch.ones(batch_size, device=latents.device), latents.to(INFERENCE_DTYPE))

    def get_name(self) -> str:
        return RUN_NAME
