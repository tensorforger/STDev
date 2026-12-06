"""
Configuration of the MiniMax-H3 video latent upscaler pretraining (2x space + 2x frame rate, AR8 recipe run_0016 +
pretrain features): model sizes, the multi-resolution / multi-length clip shapes and their token classes, vk-50k
streaming, input corruption (JPEG, resize filters, H.264, tiny VAE), process layout, the fixed time schedule with an
automatic LR decay, and the visual benchmark.
"""

import functools
import math
import os
import random
from collections import Counter
from dataclasses import dataclass

from stdev.paths import MODELS_DIRECTORY
from stdev.pipelines.h3_video.model import ModelConfig, SamplerConfig

H3_VAE_DIRECTORY = MODELS_DIRECTORY / "MiniMax-H3" / "vae"
TINY_VAE_PATH = MODELS_DIRECTORY / "taeh3.safetensors"

# Per channel mean / std of target - aligned source per upscale mode (UPSCALE_MODES order: spatiotemporal, spatial,
# temporal). Spatiotemporal: AR8 table (h3video_vk50k_5k, 256 -> 512, full VAE; almost scale invariant, AR8 log round
# 0); the pretrain cache gives the same within a few % on most channels. Spatial / temporal: measured on the pretrain
# cache (h3_video_data, 2026-12-04, ~280 shards / 21M tokens per mode) with
# scripts/pipelines/h3_video/tools/residual_statistics.py, which prints the tables to paste here.
RESIDUAL_MEAN_SPATIOTEMPORAL = (
    0.0812, 0.2100, 0.0084, -0.0765, -0.2339, 0.4261, -0.1982, -0.1453, 0.1933, -0.0036, -0.2269, 0.1653,
    0.2424, 0.0053, -0.4133, -0.3694, 0.2517, 0.2738, 0.3706, 0.0645, 0.5044, -0.0211, 0.4012, -0.3372,
)  # fmt: skip
RESIDUAL_STD_SPATIOTEMPORAL = (
    0.4152, 0.4947, 0.3805, 0.3218, 0.4494, 0.4168, 0.6577, 0.4873, 0.6400, 0.3322, 0.5313, 0.5882,
    0.7035, 0.6350, 0.8754, 0.8820, 0.8373, 0.7010, 0.8035, 0.7479, 0.7177, 0.6524, 0.8969, 0.7342,
)  # fmt: skip
RESIDUAL_MEAN_SPATIAL = (
    0.0519, 0.1268, -0.0282, -0.0593, -0.2113, 0.3821, -0.3634, -0.1362, 0.1631, -0.0052, -0.3893, 0.2613,
    0.2977, -0.0428, -0.2786, -0.2737, -0.0658, -0.0819, 0.3837, 0.0646, 0.2568, -0.0045, 0.2356, -0.7181,
)  # fmt: skip
RESIDUAL_STD_SPATIAL = (
    0.2846, 0.3959, 0.2374, 0.2306, 0.3787, 0.3527, 0.5847, 0.4163, 0.5943, 0.2869, 0.4650, 0.5449,
    0.6827, 0.5877, 0.8595, 0.8821, 0.7677, 0.6557, 0.7773, 0.7925, 0.7514, 0.6381, 0.9482, 0.7913,
)  # fmt: skip
RESIDUAL_MEAN_TEMPORAL = (
    0.0460, 0.1295, 0.0230, -0.0224, -0.0280, 0.0638, 0.1215, -0.0153, 0.0522, 0.0024, 0.1461, -0.1267,
    0.0240, 0.0610, -0.1182, 0.0260, -0.0409, 0.2689, -0.0192, -0.1781, -0.0751, 0.0123, -0.0182, 0.0749,
)  # fmt: skip
RESIDUAL_STD_TEMPORAL = (
    0.3354, 0.4177, 0.2939, 0.2254, 0.2753, 0.3001, 0.4063, 0.3522, 0.3819, 0.2199, 0.3722, 0.3946,
    0.4482, 0.4391, 0.6012, 0.5818, 0.4199, 0.5140, 0.4650, 0.4673, 0.4304, 0.4352, 0.5479, 0.4389,
)  # fmt: skip
RESIDUAL_MEAN = (RESIDUAL_MEAN_SPATIOTEMPORAL, RESIDUAL_MEAN_SPATIAL, RESIDUAL_MEAN_TEMPORAL)
RESIDUAL_STD = (RESIDUAL_STD_SPATIOTEMPORAL, RESIDUAL_STD_SPATIAL, RESIDUAL_STD_TEMPORAL)

# Model sizes (run_0016 shape scaled; head dim 64, MLP 4x, 3D window attention every 4th block).
# s1m (0.84M) is the preflight smoke model (docs/compiled_training_preflight.md): same block types and graph variants
# (3D attention block, checkpointing settings); GPU time ~0 so host overhead shows directly. Compiles as slowly as the
# big sizes (~12 min: time is per dynamic graph, not per parameter).
MODEL_SIZES: dict[str, ModelConfig] = {
    "s1m": ModelConfig(width=64, depth=4, head_dim=32, condition_dim=64),
    "s64m": ModelConfig(width=384, depth=12),
    "s259m": ModelConfig(width=768, depth=16),
    "s432m": ModelConfig(width=1024, depth=16),
}
DEFAULT_MODEL_SIZE = "s259m"
# Peak LR per size: AR8 1.7e-3 at width 384 (1e-3...2.5e-3 equal), scaled ~1 / width.
LEARNING_RATES = {"s1m": 2e-3, "s64m": 1.7e-3, "s259m": 1.0e-3, "s432m": 7e-4}
BENCHMARK_SAMPLER = SamplerConfig(steps=30, shift=2.0, noise_scale=1.0)

# ---------------------------------------------------------------- clip shapes
# Source frames are every second target frame (12 fps -> 24 fps). Target windows of 39 frames (12 latents, input 22
# frames / 7 latents) or 73 frames (22 latents, input 39 frames / 12 latents).
LENGTH_MODES = {"f39": (39, 22), "f73": (73, 39)}
# Upscale mode per clip (share of clips = share of windows; user decision 2026-12-04): spatiotemporal (half size,
# 12 fps input), spatial (half size, 24 fps input: all target frames), temporal (full size, 12 fps input).
UPSCALE_MODE_SHARES = {"spatiotemporal": 0.5, "spatial": 0.25, "temporal": 0.25}
# Share of produced windows (samples) by length mode; a clip yields 6 f39 or 4 f73 windows.
LONG_WINDOW_SHARE = float(os.environ.get("H3_VIDEO_LONG_WINDOW_SHARE", "0.2"))
if not 0.0 < LONG_WINDOW_SHARE < 1.0:
    raise ValueError("H3_VIDEO_LONG_WINDOW_SHARE must be strictly between 0 and 1.")
LENGTH_SAMPLE_SHARES = {"f39": 1.0 - LONG_WINDOW_SHARE, "f73": LONG_WINDOW_SHARE}
WINDOWS_PER_CLIP = {"f39": 6, "f73": 4}
# Target area log-uniform in [MIN_TARGET_AREA, MAX_TARGET_AREA] px, aspect (w / h) log-uniform in ASPECT_LIMITS,
# sides multiples of TARGET_SIDE_MULTIPLE px (target latents multiples of 8 = window size; the padding augmentation of
# the trainer covers other sizes) in [MIN_TARGET_SIDE, MAX_TARGET_SIDE] (vk-50k clips are 1024 x 1024: no upsampling).
MIN_TARGET_AREA = 256 * 256
MAX_TARGET_AREA = 1024 * 1024
ASPECT_LIMITS = (0.4, 2.5)
TARGET_SIDE_MULTIPLE = 128
MIN_TARGET_SIDE = 256
MAX_TARGET_SIDE = 1024
SOURCE_CLIP_SIDE = 1024
# Crop of the 1024 x 1024 clip before the INTER_AREA resize: scale factor >= 1 (no upsampling), skewed towards the
# largest crop of the target aspect.
MIN_CROP_FRACTION = 0.5

# Token classes: target latent tokens per sample (frames x h x w), equal log ranges. All ranks train on the same class
# per micro-step; a micro-batch holds samples of one shape (one shard), MICRO_BATCH_TOKENS per micro-batch at most.
TOKEN_CLASS_COUNT = 8
MICRO_BATCH_TOKENS = 48 * 1024
SHARD_MICRO_BATCHES = 2
# Gradient checkpointed blocks by micro-batch token count (upper bounds), per model size (dev/h3_video_pretrain/
# model_memory.py, RTX 5090: s259m 8 blocks at 49k tokens 24 GB / 80k tokens/s, 16 blocks 7.8 GB / 72k tokens/s;
# s432m 8 blocks at 35k tokens 24.8 GB / 51k tokens/s, 16 blocks 11.3 GB at 49k / 45k tokens/s). Standalone numbers
# exclude AdamW state (16 B/param) and the fp32 EMA on rank 0: s432m with (12k, 0), (38k, 8) went OOM on rank 0 in
# training (29.9 GB peak at step 50), hence the lower bounds.
CHECKPOINTED_BLOCKS = {
    "s1m": ((16_000, 0), (50_000, 2), (100_000, 4)),  # same switch points as s259m: exercises the same graph variants
    "s64m": ((100_000, 0),),
    "s259m": ((24_576, 0), (50_000, 8), (100_000, 16)),  # RTX 5090 temporal mode: 0 blocks <= 27.9k, 8 <= 52.7k
    "s432m": ((8_000, 0), (28_000, 8), (100_000, 16)),
}


@dataclass(frozen=True)
class ClipShape:
    """
    Target shape of a training window in pixels (frames, height, width) and its latent sizes.
    """

    length_mode: str
    height: int
    width: int
    upscale_mode: str = "spatiotemporal"

    @property
    def target_frames(self) -> int:
        return LENGTH_MODES[self.length_mode][0]

    @property
    def source_frames(self) -> int:
        return self.target_frames if self.upscale_mode == "spatial" else LENGTH_MODES[self.length_mode][1]

    @property
    def source_scale(self) -> int:
        """Pixel size ratio target / source: 1 for the temporal mode, else 2."""
        return 1 if self.upscale_mode == "temporal" else 2

    @property
    def target_latent_shape(self) -> tuple[int, int, int]:
        return (2 + 5 * ((self.target_frames - 5) // 17), self.height // 16, self.width // 16)

    @property
    def source_latent_shape(self) -> tuple[int, int, int]:
        source_divisor = 16 * self.source_scale
        return (2 + 5 * ((self.source_frames - 5) // 17), self.height // source_divisor, self.width // source_divisor)

    @property
    def tokens(self) -> int:
        return math.prod(self.target_latent_shape)

    @property
    def micro_batch_size(self) -> int:
        return max(1, MICRO_BATCH_TOKENS // self.tokens)

    @property
    def name(self) -> str:
        return f"{self.upscale_mode}_{self.length_mode}_{self.height}x{self.width}"


def round_side(value: float) -> int:
    return int(min(MAX_TARGET_SIDE, max(MIN_TARGET_SIDE, round(value / TARGET_SIDE_MULTIPLE) * TARGET_SIDE_MULTIPLE)))


def draw_clip_shape(generator: random.Random, length_mode: str) -> ClipShape:
    """
    Random target size: log-uniform area and aspect, sides rounded to TARGET_SIDE_MULTIPLE and clamped.
    """
    area = math.exp(generator.uniform(math.log(MIN_TARGET_AREA), math.log(MAX_TARGET_AREA)))
    aspect = math.exp(generator.uniform(math.log(ASPECT_LIMITS[0]), math.log(ASPECT_LIMITS[1])))
    width = round_side(math.sqrt(area * aspect))
    height = round_side(math.sqrt(area / aspect))
    return ClipShape(length_mode, height, width)


def clip_length_probabilities() -> dict[str, float]:
    """
    Probability of a length mode per clip so that produced windows follow LENGTH_SAMPLE_SHARES.
    """
    weights = {mode: share / WINDOWS_PER_CLIP[mode] for mode, share in LENGTH_SAMPLE_SHARES.items()}
    total = sum(weights.values())
    return {mode: weight / total for mode, weight in weights.items()}


@dataclass(frozen=True)
class TokenClass:
    """
    Range of target tokens per sample [min_tokens, max_tokens) with its share of produced samples (Monte Carlo of the
    shape distribution).
    """

    name: str
    min_tokens: int
    max_tokens: int
    sample_share: float


@functools.cache
def _shape_distribution() -> dict[ClipShape, float]:
    """Estimate spatial frequencies once and apply the requested length shares to every observed spatial shape."""
    generator = random.Random(0)
    samples = 200_000
    spatial_counts = Counter(draw_clip_shape(generator, "f39") for _ in range(samples))
    return {
        ClipShape(length_mode, shape.height, shape.width): length_share * count / samples
        for shape, count in spatial_counts.items()
        for length_mode, length_share in LENGTH_SAMPLE_SHARES.items()
    }


def make_token_classes() -> tuple[TokenClass, ...]:
    shapes = _shape_distribution()
    minimum = min(shape.tokens for shape in shapes)
    maximum = max(shape.tokens for shape in shapes) + 1
    ratio = (maximum / minimum) ** (1.0 / TOKEN_CLASS_COUNT)
    edges = [round(minimum * ratio**index) for index in range(TOKEN_CLASS_COUNT)] + [maximum]
    classes = []
    for index in range(TOKEN_CLASS_COUNT):
        share = sum(weight for shape, weight in shapes.items() if edges[index] <= shape.tokens < edges[index + 1])
        classes.append(TokenClass(f"tokens_{index}", edges[index], edges[index + 1], share))
    return tuple(token_class for token_class in classes if token_class.sample_share > 0)


TOKEN_CLASSES = make_token_classes()
TOKEN_CLASS_BY_NAME = {token_class.name: token_class for token_class in TOKEN_CLASSES}


def token_class_of(shape: ClipShape) -> TokenClass:
    return next(
        (token_class for token_class in TOKEN_CLASSES if shape.tokens < token_class.max_tokens), TOKEN_CLASSES[-1]
    )


def mean_micro_batch_size(token_class: TokenClass) -> float:
    return sum(
        shape.micro_batch_size * weight for shape, weight in _shape_distribution().items()
        if token_class.min_tokens <= shape.tokens < token_class.max_tokens
    ) / token_class.sample_share


@functools.cache
def micro_step_probabilities() -> dict[str, float]:
    """
    Probability of each token class per micro-step so that consumed samples follow the produced shares.
    """
    weights = {
        token_class.name: token_class.sample_share / mean_micro_batch_size(token_class) for token_class in TOKEN_CLASSES
    }
    total = sum(weights.values())
    return {name: weight / total for name, weight in weights.items()}


def checkpointed_blocks_for(model_size: str, micro_batch_tokens: int, depth: int) -> int:
    limits = CHECKPOINTED_BLOCKS[model_size]
    blocks = next((count for limit, count in limits if micro_batch_tokens <= limit), limits[-1][1])
    return min(depth, blocks)


def forward_batch_size_for(model_size: str, batch_size: int, micro_batch_tokens: int, world_size: int) -> int:
    """Split an even single-rank s259m batch when both halves fit without activation recomputation."""
    if model_size == "s259m" and world_size == 1 and batch_size % 2 == 0:
        uncheckpointed_limit = CHECKPOINTED_BLOCKS[model_size][0][0]
        if uncheckpointed_limit < micro_batch_tokens <= 2 * uncheckpointed_limit:
            return batch_size // 2
    return batch_size


# ---------------------------------------------------------------- data source
VIDEO_BUCKET = "vk-50k"
VIDEO_KEY_PREFIX = "videos/"
CLIP_FRAMES = 129
# H3 needs 5 + 17n frames: the target is encoded once over frames 0..123 (37 latents); windows start at multiples of
# 17 frames (latent multiples of 5, bit exact crops). The 12 fps input is encoded as two phase sequences: frames
# 0, 2, ..., 110 (56 frames) for windows starting at 0, 34, 68 and frames 17, 19, ..., 127 for 17, 51, 85 (half size
# for spatiotemporal, full size for temporal clips). Spatial clips encode the half size input over the target frames
# 0..123 (one sequence, windows at the target latent positions).
TARGET_ENCODE_FRAMES = 124
PHASE_STARTS = (0, 17)
PHASE_ENCODE_FRAMES = 56
# The benchmark (first 1000 of the AR8 selection) and the off-size clips are never trained on (AR8 selection rule:
# sorted mp4 keys shuffled with SELECTION_SEED).
SELECTION_SEED = 8
HELD_OUT_CLIPS = 1000
VIDEO_SEED = 0

# ---------------------------------------------------------------- input corruption
# The low resolution 12 fps input of a phase sequence is clean (INTER_AREA from the crop, = benchmark input) or
# corrupted; the target and hff stay clean. Resize variants use another filter from the crop; "jpeg" compresses every
# frame (quality JPEG_QUALITY_MAX - (MAX - MIN) u^2); "h264" re-encodes the 12 fps sequence with libx264 at CRF
# H264_CRF_MIN + (MAX - MIN) u^1.5 (preset H264_PRESET); "tiny_roundtrip" decodes the taeh3 encode of the clean input
# and encodes that with the full VAE; "tiny_latents" uses the taeh3 latents of the clean input directly.
SOURCE_VARIANTS = (
    "clean",
    "jpeg",
    "nearest",
    "antialias",
    "bicubic",
    "lanczos",
    "h264",
    "tiny_roundtrip",
    "tiny_latents",
)
SOURCE_VARIANT_WEIGHTS = {
    "clean": 66.0,
    "jpeg": 6.0,
    "nearest": 2.5,
    "antialias": 2.5,
    "bicubic": 2.5,
    "lanczos": 2.5,
    "h264": 12.0,
    "tiny_roundtrip": 3.0,
    "tiny_latents": 3.0,
}
GPU_VARIANTS = ("tiny_roundtrip", "tiny_latents")
# Variants that need a resize; the temporal mode (full size input) draws from the others.
RESIZE_VARIANTS = ("nearest", "antialias", "bicubic", "lanczos")
JPEG_QUALITY_MIN = 20
JPEG_QUALITY_MAX = 95
H264_CRF_MIN = 26
H264_CRF_MAX = 45
H264_PRESET = "veryfast"
SOURCE_FPS = 12
TARGET_FPS = 24

# ---------------------------------------------------------------- processes
CLIP_WORKERS = 40
CLIP_QUEUE_SIZE = 12
SHARED_MEMORY_DIRECTORY = "/dev/shm/h3_video_producer"
CACHE_SIZE_LIMIT_BYTES = 150 * 1024**3
EVICTION_INTERVAL_SECONDS = 60.0
# A shape whose pending samples are older than this is written as a partial shard.
PENDING_SHARD_MAX_SECONDS = 600.0
H3_ENCODER_BFLOAT16 = True
# The encoder on the GPU of the benchmark watcher keeps at most this share of the memory (the watcher needs ~10 GB).
SHARED_GPU_ENCODER_MEMORY_FRACTION = 0.55
# Encoder pieces per compiled call on the shared GPU: 8 (the default) peaks above 0.55 x 32 GB on 1024^2 targets
# (OOM in h3_video_pretrain_v1 at start); 4 halves the activation peak.
SHARED_GPU_ENCODER_PIECES_PER_CALL = 4

TRAINING_GPUS = (0, 1, 2, 3, 4)
ENCODER_GPUS = (5, 6, 7)
WARMUP_MIN_SAMPLES = 3000
WARMUP_MIN_SHARDS_PER_CLASS = 4
DATA_WORKERS_PER_CLASS = 2

# ---------------------------------------------------------------- training
SEED = 0
TRAINING_HOURS = 24.0
DECAY_FRACTION = 0.45
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.05
# In target latent tokens (AR8: 1000 steps of 4 x 12288 tokens).
WARMUP_TOKENS = 100_000_000
# (fraction of the training time, gradient accumulation factor); the LR is held at the batch step.
ACCUMULATION_SCHEDULE = ((0.0, 1), (0.15, 2))
GRADIENT_CLIP_NORM = 1.0
TRAINING_SIGMA_SHIFT = 1.0
HFF_DROPOUT_PROBABILITY = 0.1
# Random crop + replicate padding of the source (AR8): probability per micro-batch, 1..PAD_MAX source tokens per axis.
PAD_PROBABILITY = 0.5
PAD_MAX = 3
EMA_DECAY = 0.9999
LOG_INTERVAL_STEPS = 25
CONTROL_CHECK_INTERVAL_STEPS = 10
CHECKPOINT_INTERVAL_SECONDS = 1800.0
SNAPSHOT_INTERVAL_SECONDS = 3600.0
KEPT_CHECKPOINTS = 2
UPLOAD_INTERVAL_SECONDS = 3 * 3600.0
UPLOAD_BUCKET = "checkpoints"
KEPT_UPLOADS = 2
DYNAMO_CACHE_SIZE_LIMIT = 64

# ---------------------------------------------------------------- visual benchmark
# 10 held-out benchmark clips at mixed target shapes (length mode, height px, width px; 576 is off the 128 px grid:
# padding check), decoded with the full VAE every snapshot.
VISUAL_BENCHMARK_SHAPES = (
    ("f39", 512, 512, "spatiotemporal"),
    ("f39", 512, 512, "spatiotemporal"),
    ("f39", 512, 512, "spatial"),
    ("f39", 256, 256, "spatiotemporal"),
    ("f39", 576, 1024, "spatiotemporal"),
    ("f39", 576, 1024, "temporal"),
    ("f39", 1024, 1024, "spatiotemporal"),
    ("f39", 768, 384, "spatial"),
    ("f73", 512, 512, "spatiotemporal"),
    ("f73", 512, 896, "temporal"),
)
VISUAL_BENCHMARK_SEED = 3
