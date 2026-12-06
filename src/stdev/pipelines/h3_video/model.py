"""
MiniMax-H3 video latent upscaler (2x space + 2x frame rate): the AR8 recipe window transformer (run_0016) with the
pretrain conditioning (noise level + Immerkaer hff with a learned null) and configurable size.

Window transformer on the full resolution target latent grid, frames folded into the batch: DiT adaLN-zero blocks,
shifted 8x8 windows with axial RoPE and QK-norm, a bidirectional gated depthwise temporal convolution in every block,
a full 3D window attention (8x8 over all frames) in every `spatiotemporal_every`-th block, GELU MLP with a depthwise
3x3 convolution; learned source path (residual blocks per source frame, pixel shuffle 2x, time interpolation +
zero initialized correction), chunk phase embedding. Rectified flow on the per channel normalized residual over the
aligned source (time interpolation by H3 latent time centers + bilinear 2x); the residual statistics are buffers.

Latents are normalized H3 video latents [B, 24, T, H, W] (16x spatial compression, 5 + 17n pixel frames -> 2 + 5n
latents). Three upscale modes (UPSCALE_MODES), told apart by the source / target shapes (as in the Wan 2.1 model):
- spatiotemporal: [B, 24, T_s, h, w] at 12 fps -> [B, 24, T_t, 2h, 2w] at 24 fps,
- spatial: [B, 24, T, h, w] -> [B, 24, T, 2h, 2w] (same frames),
- temporal: [B, 24, T_s, H, W] at 12 fps -> [B, 24, T_t, H, W] at 24 fps,
with output frame k at input time k / 2 (T_s = 7 -> T_t = 12 for 22 -> 39 frames, 12 -> 22 for 39 -> 73). The mode
enters as a learned embedding of the condition and selects its own residual statistics; the source path skips the
spatial upsampling / the time interpolation when the mode does not need it.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch._functorch.config
import torch._inductor.config
import torch.fx.experimental._config as fx_config
import torch.nn as nn
import torch.nn.functional as functional
from torch.utils.checkpoint import checkpoint

# Shape-agnostic compiled blocks: without duck shaping, equal sizes of unrelated dims (e.g. B * T == H of the first
# compiled shape) do not share a symbol, which otherwise specializes the graph and recompiles every new shape.
fx_config.use_duck_shape = False

LATENT_CHANNELS = 24
SOURCE_FRAME_STEP = 2
H3_CHUNK_FRAMES = 17
H3_LATENTS_PER_CHUNK = 5
H3_TOKEN_DROP = 3
FREQUENCY_DIM = 256
SIGMA_SCALE = 1000.0
HFF_SCALE = 1000.0
MAX_NORM_GROUPS = 32
WINDOW_SIZE = 8
ROPE_BASE = 100.0
TEMPORAL_OFFSETS = (-1, 0, 1)
UPSCALE_MODES = ("spatiotemporal", "spatial", "temporal")


def upscale_mode_index(source_size: tuple[int, ...], target_size: tuple[int, ...]) -> int:
    """
    args:
        source_size, target_size: (T, H, W) latent sizes (trailing dims of [B, C, T, H, W] work as well)
    returns:
        index into UPSCALE_MODES
    """
    source_frames, source_height, source_width = source_size[-3:]
    target_frames, target_height, target_width = target_size[-3:]
    is_spatial = (target_height, target_width) != (source_height, source_width)
    is_temporal = target_frames != source_frames
    if is_spatial:
        assert (target_height, target_width) == (2 * source_height, 2 * source_width), (source_size, target_size)
    if not is_spatial and not is_temporal:
        raise ValueError(f"source {source_size} and target {target_size} have the same shape")
    return UPSCALE_MODES.index("spatiotemporal" if is_spatial and is_temporal else "spatial" if is_spatial else "temporal")


@dataclass(frozen=True)
class ModelConfig:
    width: int
    depth: int
    head_dim: int = 64
    mlp_ratio: int = 4
    condition_dim: int = 512
    source_encoder_blocks: int = 2
    spatiotemporal_every: int = 4

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SamplerConfig:
    steps: int
    shift: float
    noise_scale: float


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """
    args:
        sigmas: [...], values: [0...1], 1 is pure noise
    returns:
        shifted_sigmas: [...], moved towards noise for shift > 1 (SD3)
    """
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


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
            clamped = [min(frame, num_pixel_frames - 1) for frame in frames]
            centers.append(sum(clamped) / len(clamped) * frame_step)
    return centers[: len(centers) - H3_TOKEN_DROP]


def pixel_frames_of(num_latent_frames: int) -> int:
    return 5 + H3_CHUNK_FRAMES * ((num_latent_frames - 2) // H3_LATENTS_PER_CHUNK)


def source_latent_frames_for(target_latent_frames: int) -> int:
    """
    Source latents of a target clip in the pipeline pairing: 39 -> 22, 73 -> 39, 107 -> 56 pixel frames.
    """
    return {12: 7, 22: 12, 32: 17}[target_latent_frames]


def temporal_interpolation(source_frames: int, target_frames: int) -> tuple[list[int], list[int], list[float]]:
    """
    For every target latent: the source latents before / after its time and the linear weight of the second one.

    returns:
        first_indices, second_indices, second_weights: [target_frames] each
    """
    source_times = latent_time_centers(pixel_frames_of(source_frames), SOURCE_FRAME_STEP)
    target_times = latent_time_centers(pixel_frames_of(target_frames), 1.0)
    first_indices, second_indices, weights = [], [], []
    for time_value in target_times:
        second = next(
            (index for index, source_time in enumerate(source_times) if source_time >= time_value),
            len(source_times) - 1,
        )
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


def resample_time(features: torch.Tensor, target_frames: int) -> torch.Tensor:
    """
    args:
        features: [B, C, T_source, H, W]
    returns:
        features: [B, C, T_target, H, W], linear interpolation between the source latents around each target time
    """
    first, second, weights = temporal_interpolation(features.shape[2], target_frames)
    weight = torch.tensor(weights, device=features.device, dtype=features.dtype)[None, None, :, None, None]
    return features[:, :, first] * (1 - weight) + features[:, :, second] * weight


def align_source(latents_source: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
    """
    Time interpolation by H3 latent time centers (temporal modes) and bilinear 2x (spatial modes).

    args:
        latents_source: [B, C, T_source, h, w]
        target_size: (T_target, H, W), H = 2h or h
    returns:
        latents_aligned: [B, C, T_target, H, W]
    """
    target_frames, target_height, target_width = target_size
    resampled = latents_source
    if target_frames != latents_source.shape[2]:
        resampled = resample_time(latents_source, target_frames)
    if (target_height, target_width) == tuple(resampled.shape[3:]):
        return resampled
    batch_size, channels, frames, height, width = resampled.shape
    folded = resampled.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width)
    upsampled = functional.interpolate(folded, scale_factor=2, mode="bilinear", align_corners=False)
    return upsampled.reshape(batch_size, frames, channels, 2 * height, 2 * width).permute(0, 2, 1, 3, 4)


def pad_source(latents: torch.Tensor, spatial: bool = True) -> torch.Tensor:
    """
    Replicate padding at the bottom / right so that the output grid (2x for spatial modes) is divisible by
    WINDOW_SIZE (the output is cropped back).

    args:
        latents: [B, C, T, h, w]
    returns:
        latents: [B, C, T, h', w'], (2 if spatial else 1) * h' and w' divisible by WINDOW_SIZE
    """
    multiple = WINDOW_SIZE // 2 if spatial else WINDOW_SIZE
    pad_height = (-latents.shape[-2]) % multiple
    pad_width = (-latents.shape[-1]) % multiple
    if pad_height == 0 and pad_width == 0:
        return latents
    return functional.pad(latents, (0, pad_width, 0, pad_height, 0, 0), mode="replicate")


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
    exponents = torch.arange(half_dim, device=values.device, dtype=torch.float32) / half_dim
    frequencies = torch.exp(-math.log(10000.0) * exponents)
    angles = values.float()[:, None] * scale * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ConditioningEncoder(nn.Module):
    """
    RMS normalized sum of MLP embeddings of the noise level and of the hff (dropped hff uses a learned null embedding)
    and a learned embedding of the upscale mode.
    """

    def __init__(self, condition_dim: int) -> None:
        super().__init__()
        self.sigma_projection = self._make_projection(condition_dim)
        self.hff_projection = self._make_projection(condition_dim)
        self.guidance_projection: nn.Sequential | None = None
        self.null_hff = nn.Parameter(torch.zeros(condition_dim))
        self.mode_embedding = nn.Embedding(len(UPSCALE_MODES), condition_dim)
        nn.init.normal_(self.mode_embedding.weight, std=0.02)

    @staticmethod
    def _make_projection(condition_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(FREQUENCY_DIM, condition_dim), nn.SiLU(), nn.Linear(condition_dim, condition_dim)
        )

    def forward(
        self, sigmas: torch.Tensor, hff: torch.Tensor, hff_mask: torch.Tensor, modes: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
            hff: [B], values: [0...1] (any value where hff_mask is False)
            hff_mask: [B], dtype: torch.bool, False = null hff
            modes: [B], dtype: torch.long, index into UPSCALE_MODES
        returns:
            condition: [B, condition_dim]
        """
        weight_dtype = self.sigma_projection[0].weight.dtype
        sigma_embedding = self.sigma_projection(sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype))
        hff_embedding = self.hff_projection(sinusoidal_embedding(hff.nan_to_num(0.0), HFF_SCALE).to(weight_dtype))
        hff_embedding = torch.where(hff_mask[:, None], hff_embedding, self.null_hff.to(hff_embedding.dtype)[None])
        condition = sigma_embedding + hff_embedding + self.mode_embedding(modes).to(hff_embedding.dtype)
        if self.guidance_projection is not None:
            scales = torch.ones_like(sigmas) if guidance is None else guidance
            condition = condition + self.guidance_projection(sinusoidal_embedding(scales - 1, 500.0).to(weight_dtype))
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
    Learned upsampling of the source latents: residual blocks per source frame, pixel shuffle 2x (spatial modes),
    linear resampling to the target latent times plus a zero initialized correction from the two source frames around
    each target time (temporal modes). Parameters of a skipped step get a zero gradient (DDP needs every parameter
    in every backward).
    """

    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(LATENT_CHANNELS, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(channels) for _ in range(blocks)))
        self.upsample_norm = make_group_norm(channels)
        self.upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.temporal_correction = nn.Conv2d(2 * channels, channels, 1)
        nn.init.zeros_(self.temporal_correction.weight)
        nn.init.zeros_(self.temporal_correction.bias)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, latents_source: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, T_source, h, w]
            target_size: (T_target, H, W), H = 2h (spatial modes) or h
        returns:
            features: [B * T_target, D, H, W]
        """
        batch_size, channels, source_frames, height, width = latents_source.shape
        target_frames, target_height, target_width = target_size
        folded = latents_source.permute(0, 2, 1, 3, 4).reshape(batch_size * source_frames, channels, height, width)
        features = self.blocks(self.input_conv(folded))
        skipped: list[nn.Parameter] = []
        if (target_height, target_width) != (height, width):
            features = functional.pixel_shuffle(self.upsample(functional.silu(self.upsample_norm(features))), 2)
        else:
            skipped += [*self.upsample.parameters(), *self.upsample_norm.parameters()]
        dim = features.shape[1]
        if target_frames == source_frames:
            skipped += list(self.temporal_correction.parameters())
            output = self.output(features)
        else:
            features = features.reshape(batch_size, source_frames, dim, target_height, target_width)
            features = features.permute(0, 2, 1, 3, 4)
            first, second, _ = temporal_interpolation(source_frames, target_frames)
            interpolated = resample_time(features, target_frames)  # [B, D, T_target, H, W]
            pair = torch.cat([features[:, :, first], features[:, :, second]], dim=1)  # [B, 2D, T_target, H, W]
            pair = pair.permute(0, 2, 1, 3, 4).reshape(batch_size * target_frames, 2 * dim, target_height, target_width)
            interpolated = interpolated.permute(0, 2, 1, 3, 4).reshape(
                batch_size * target_frames, dim, target_height, target_width
            )
            output = self.output(interpolated + self.temporal_correction(pair))
        if skipped and self.training:
            output = output + 0.0 * sum(parameter.sum() for parameter in skipped).to(output.dtype)
        return output


def window_partition(tokens: torch.Tensor, window: int = WINDOW_SIZE) -> torch.Tensor:
    """
    args:
        tokens: [N, H, W, D]
    returns:
        windows: [N, windows, window * window, D]
    """
    count, height, width, dim = tokens.shape
    torch._check(height % window == 0)
    torch._check(width % window == 0)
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
    grid = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 2).float()


class TemporalConvolution(nn.Module):
    """
    Bidirectional gated depthwise temporal convolution (zero padding): out_t = W_o (silu(g_t) * sum_o w_o v_{t+o}).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.input = nn.Linear(dim, 2 * dim)
        self.weight = nn.Parameter(torch.zeros(len(TEMPORAL_OFFSETS), dim))
        with torch.no_grad():
            for index, offset in enumerate(TEMPORAL_OFFSETS):
                self.weight[index].fill_(1.0) if offset == 0 else self.weight[index].normal_(0.0, 0.5)
        self.output = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, num_frames: int) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
        returns:
            mixed: [B * T, H, W, D]
        """
        count, height, width, dim = tokens.shape
        projected = self.input(tokens).reshape(count // num_frames, num_frames, height, width, 2 * dim)
        gate, value = projected.chunk(2, dim=-1)
        before = max(0, -min(TEMPORAL_OFFSETS))
        after = max(0, max(TEMPORAL_OFFSETS))
        padded = functional.pad(value, (0, 0, 0, 0, 0, 0, before, after))
        mixed = sum(
            self.weight[index] * padded[:, before + offset : before + offset + num_frames]
            for index, offset in enumerate(TEMPORAL_OFFSETS)
        )
        return self.output((functional.silu(gate) * mixed).reshape(count, height, width, dim))


class SpatiotemporalWindowAttention(nn.Module):
    """
    Full 3D window attention: a (shifted) WINDOW_SIZE window over all frames of the clip (bidirectional), 3-axis RoPE
    (frame, row, column), QK-norm.
    """

    def __init__(self, dim: int, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.heads = dim // head_dim
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(head_dim, eps=1e-6)

    def forward(self, tokens: torch.Tensor, num_frames: int, shifted: bool) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
        returns:
            attended: [B * T, H, W, D]
        """
        window = WINDOW_SIZE
        shift = window // 2 if shifted else 0
        count, height, width, dim = tokens.shape
        batch_size = count // num_frames
        if shift:
            tokens = torch.roll(tokens, (-shift, -shift), dims=(1, 2))
        windows = window_partition(self.qkv(tokens), window)  # [B * T, windows, t, 3D]
        num_windows = windows.shape[1]
        windows = windows.reshape(batch_size, num_frames, num_windows, window**2, 3 * dim).transpose(1, 2)
        qkv = windows.reshape(batch_size * num_windows, num_frames * window**2, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        grid = window_grid(window)
        coordinates = torch.cat([functional.pad(grid, (1, 0), value=float(frame)) for frame in range(num_frames)])
        cosine, sine = axial_rope_tables(coordinates, self.head_dim)
        cosine, sine = cosine.to(tokens.device), sine.to(tokens.device)
        query = apply_rope(self.query_norm(query), cosine, sine)
        key = apply_rope(self.key_norm(key), cosine, sine)
        attended = functional.scaled_dot_product_attention(query, key, value)  # [B * windows, heads, T * t, Dh]
        attended = attended.transpose(1, 2).reshape(batch_size, num_windows, num_frames, window**2, dim)
        attended = attended.transpose(1, 2).reshape(count, num_windows, window**2, dim)
        attended = window_merge(self.output(attended), height, width, window)
        if shift:
            attended = torch.roll(attended, (shift, shift), dims=(1, 2))
        return attended


@torch.compiler.disable
def eager_convolution(convolution: nn.Conv2d, features: torch.Tensor) -> torch.Tensor:
    """
    Runs a convolution outside the compiled graph: the inductor lowering of the convolution backward specializes the
    spatial sizes, which would recompile the shape-agnostic blocks for every new latent size.
    """
    return convolution(features)


class TransformerBlock(nn.Module):
    """
    DiT block with adaLN-zero: (shifted, mask-free) window self-attention with axial RoPE and QK-norm, the temporal
    convolution, optionally a full spatiotemporal window attention, GELU MLP with a depthwise 3x3 convolution.
    """

    def __init__(self, config: ModelConfig, shifted: bool, spatiotemporal: bool) -> None:
        super().__init__()
        dim = config.width
        hidden = config.mlp_ratio * dim
        self.head_dim = config.head_dim
        self.heads = dim // config.head_dim
        self.shifted = shifted
        self.shift = WINDOW_SIZE // 2 if shifted else 0
        self.num_sublayers = 4 if spatiotemporal else 3
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 3 * self.num_sublayers * dim))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        cosine, sine = axial_rope_tables(window_grid(WINDOW_SIZE), config.head_dim)
        self.register_buffer("rope_cos", cosine, persistent=False)
        self.register_buffer("rope_sin", sine, persistent=False)
        self.temporal = TemporalConvolution(dim)
        self.spatiotemporal = SpatiotemporalWindowAttention(dim, config.head_dim) if spatiotemporal else None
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
        windows = window_partition(self.qkv(tokens))
        num_windows, window_tokens = windows.shape[1], windows.shape[2]
        qkv = windows.reshape(count * num_windows, window_tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        query = apply_rope(self.query_norm(qkv[0]), self.rope_cos, self.rope_sin)
        key = apply_rope(self.key_norm(qkv[1]), self.rope_cos, self.rope_sin)
        attended = functional.scaled_dot_product_attention(query, key, qkv[2])
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        attended = window_merge(self.attention_output(attended), height, width)
        if self.shift:
            attended = torch.roll(attended, (self.shift, self.shift), dims=(1, 2))
        return attended

    def _feed_forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.feed_forward_input(tokens).permute(0, 3, 1, 2)
        hidden = eager_convolution(self.feed_forward_conv, hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor, num_frames: int) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
            condition: [B * T, condition_dim]
        returns:
            tokens: [B * T, H, W, D]
        """
        modulation = self.modulation(condition)[:, None, None, :].chunk(3 * self.num_sublayers, dim=-1)
        shift_a, scale_a, gate_a, shift_t, scale_t, gate_t, shift_f, scale_f, gate_f = modulation[:9]
        tokens = tokens + gate_a * self._attention(self.norm(tokens) * (1 + scale_a) + shift_a)
        tokens = tokens + gate_t * self.temporal(self.norm(tokens) * (1 + scale_t) + shift_t, num_frames)
        if self.spatiotemporal is not None:
            shift_s, scale_s, gate_s = modulation[9:]
            normed = self.norm(tokens) * (1 + scale_s) + shift_s
            tokens = tokens + gate_s * self.spatiotemporal(normed, num_frames, self.shifted)
        return tokens + gate_f * self._feed_forward(self.norm(tokens) * (1 + scale_f) + shift_f)


class H3VideoUpscalerTransformer(nn.Module):
    """
    The upscaler: 3x3 convolution stem on [noisy residual, aligned source] + learned source path + chunk phase
    embedding, `depth` blocks alternating regular and shifted windows, adaLN output layer, zero initialized head.
    `checkpointed_blocks` (set per micro-batch by the trainer) recomputes the first N blocks in the backward pass.
    """

    def __init__(
        self,
        config: ModelConfig,
        residual_mean: tuple[tuple[float, ...], ...],
        residual_std: tuple[tuple[float, ...], ...],
    ) -> None:
        """
        args:
            residual_mean, residual_std: one per channel table per mode, in UPSCALE_MODES order
        """
        super().__init__()
        self.config = config
        dim = config.width
        self.conditioning = ConditioningEncoder(config.condition_dim)
        self.phase_embedding = nn.Embedding(H3_LATENTS_PER_CHUNK, dim)
        nn.init.normal_(self.phase_embedding.weight, std=0.02)
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(dim, config.source_encoder_blocks)
        every = config.spatiotemporal_every
        self.blocks = nn.ModuleList(
            TransformerBlock(config, shifted=index % 2 == 1, spatiotemporal=every > 0 and index % every == every - 1)
            for index in range(config.depth)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 2 * dim))
        nn.init.zeros_(self.output_modulation[1].weight)
        nn.init.zeros_(self.output_modulation[1].bias)
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, LATENT_CHANNELS)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        shape = (len(UPSCALE_MODES), LATENT_CHANNELS)
        self.register_buffer("residual_mean", torch.tensor(residual_mean, dtype=torch.float32).view(shape))
        self.register_buffer("residual_std", torch.tensor(residual_std, dtype=torch.float32).view(shape))
        self.checkpointed_blocks = 0

    def compile_blocks(self, dynamic: bool = True) -> None:
        """
        Shape-agnostic graphs of the transformer blocks (any latent size and frame count; the depthwise convolution
        runs eagerly between two graphs). The convolutional source encoder stays eager (small, and its convolution
        backward would specialize the sizes).
        """
        # The inductor / autograd graph caches fail on the guards of these graphs (KeyError on a symbolic input name
        # when a cached entry is looked up, torch 2.14), so every process compiles from scratch.
        torch._inductor.config.fx_graph_cache = False
        torch._functorch.config.enable_autograd_cache = False
        for module in self.blocks:
            module.compile(dynamic=dynamic)

    def residual_statistics(
        self, source_shape: tuple[int, ...], target_shape: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        returns:
            mean, std: [1, C, 1, 1, 1] of the upscale mode of these shapes
        """
        mode = upscale_mode_index(tuple(source_shape), tuple(target_shape))
        view = (1, LATENT_CHANNELS, 1, 1, 1)
        return self.residual_mean[mode].view(view), self.residual_std[mode].view(view)

    def to_residual(self, latents_target: torch.Tensor, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_target: [B, C, T, H, W]
            latents_source: [B, C, T_source, h, w] (the mode follows from the shapes)
        returns:
            residual: [B, C, T, H, W], dtype: torch.float32
        """
        target_size = tuple(latents_target.shape[2:])
        aligned = align_source(latents_source.float(), target_size)
        mean, std = self.residual_statistics(latents_source.shape, target_size)
        return (latents_target.float() - aligned - mean) / std

    def from_residual(self, residual: torch.Tensor, latents_source: torch.Tensor) -> torch.Tensor:
        target_size = tuple(residual.shape[2:])
        aligned = align_source(latents_source.float(), target_size)
        mean, std = self.residual_statistics(latents_source.shape, target_size)
        return aligned + mean + std * residual.float()

    def forward(
        self,
        noisy_residual: torch.Tensor,
        sigmas: torch.Tensor,
        latents_source: torch.Tensor,
        hff: torch.Tensor,
        hff_mask: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            guidance: optional [B] distilled HFF guidance scale, default 1
            noisy_residual: [B, C, T, H, W] (flow space), H and W divisible by WINDOW_SIZE
            sigmas: [B], values: [0...1], 1 is pure noise
            latents_source: [B, C, T_source, h, w]; the shapes select the upscale mode (h = H / 2 spatial modes, h = H
                temporal; T_source = T spatial, source_latent_frames_for(T) temporal modes)
            hff: [B], values: [0...1]
            hff_mask: [B], dtype: torch.bool, False = null hff
        returns:
            velocity: [B, C, T, H, W] (noise - residual)
        """
        batch_size, channels, num_frames, height, width = noisy_residual.shape
        target_size = (num_frames, height, width)
        mode = upscale_mode_index(tuple(latents_source.shape), target_size)
        modes = torch.full((batch_size,), mode, dtype=torch.long, device=noisy_residual.device)
        condition = self.conditioning(sigmas, hff, hff_mask, modes, guidance).repeat_interleave(num_frames, dim=0)  # [B * T, D_c]
        latents_source = latents_source.to(noisy_residual.dtype)
        stacked = torch.cat([noisy_residual, align_source(latents_source, target_size)], dim=1)  # [B, 2C, T, H, W]
        folded = stacked.permute(0, 2, 1, 3, 4).reshape(batch_size * num_frames, 2 * channels, height, width)
        features = self.input_conv(folded) + self.source_encoder(latents_source, target_size)  # [B * T, D, H, W]
        phases = torch.tensor(chunk_phases(num_frames), device=features.device).repeat(batch_size)
        tokens = features.permute(0, 2, 3, 1) + self.phase_embedding(phases).to(features.dtype)[:, None, None, :]
        for index, block in enumerate(self.blocks):
            if self.training and index < self.checkpointed_blocks:
                tokens = checkpoint(block, tokens, condition, num_frames, use_reentrant=False)
            else:
                tokens = block(tokens, condition, num_frames)
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        velocity = self.output(self.output_norm(tokens) * (1 + scale) + shift)  # [B * T, H, W, C]
        return velocity.reshape(batch_size, num_frames, height, width, channels).permute(0, 4, 1, 2, 3)


@torch.no_grad()
def upscale(
    model: H3VideoUpscalerTransformer,
    latents_source: torch.Tensor,
    target_frames: int,
    sampler: SamplerConfig,
    hff: float | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    spatial: bool = True,
    guidance: float | None = None,
) -> torch.Tensor:
    """
    Euler sampling of the residual flow with replicate padding to the window grid (output cropped back). The mode
    follows from `target_frames` (= T_source: spatial only) and `spatial` (False: temporal only).

    args:
        latents_source: [B, 24, T_source, h, w], normalized H3 latents (any h, w)
        hff: target hff in [0...1] or None (null hff)
    returns:
        latents: [B, 24, target_frames, s * h, s * w] with s = 2 if spatial else 1, dtype: torch.float32
    """
    scale = 2 if spatial else 1
    height, width = latents_source.shape[-2:]
    padded = pad_source(latents_source.float(), spatial)
    batch_size = padded.shape[0]
    device = padded.device
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (batch_size, LATENT_CHANNELS, target_frames, scale * padded.shape[-2], scale * padded.shape[-1])
    samples = sampler.noise_scale * torch.randn(shape, generator=generator, device=device)
    hff_values = torch.full((batch_size,), 0.0 if hff is None else hff, device=device)
    hff_mask = torch.full((batch_size,), hff is not None, dtype=torch.bool, device=device)
    guidance_values = None if guidance is None else torch.full_like(hff_values, guidance)
    sigmas = shift_sigmas(torch.linspace(1.0, 0.0, sampler.steps + 1, device=device), sampler.shift)
    source = padded.to(dtype)
    for current_sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        with torch.autocast("cuda", dtype=dtype):
            velocity = model(samples.to(dtype), current_sigma.expand(batch_size), source, hff_values, hff_mask, guidance_values)
        samples = samples + (next_sigma - current_sigma) * velocity.float()
    return model.from_residual(samples, padded)[..., : scale * height, : scale * width]
