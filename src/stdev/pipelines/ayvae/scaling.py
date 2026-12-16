"""Experimental design and common training step for single-device scaling trials."""

import torch

from stdev.paths import TRAINING_DATA_DIRECTORY, TRAINING_RUNS_DIRECTORY
from stdev.pipelines.ayvae.model import CHANNELS, AyUpscaler
from stdev.pipelines.flux2.model import ModelConfig
from stdev.training.ema import ModelEMA

SIZES = (
    (64, 4, 64, 128),
    (128, 6, 64, 192),
    (192, 8, 128, 320),
    (256, 10, 192, 384),
    (384, 12, 384, 512),
    (512, 14, 448, 512),
    (704, 16, 512, 512),
    (896, 20, 512, 512),
)
PROJECTION_SIZES = (
    (576, 16, 448, 512),
    (640, 16, 512, 512),
    (768, 18, 512, 512),
    (832, 20, 512, 512),
    (960, 20, 512, 512),
    (1024, 22, 576, 512),
    (1088, 22, 576, 512),
    (1152, 24, 640, 512),
    (1216, 24, 640, 512),
    (1280, 26, 640, 512),
    (1344, 26, 640, 512),
)
DATA = TRAINING_DATA_DIRECTORY / "ayvae_scaling"
ROOT = TRAINING_RUNS_DIRECTORY / "ayvae_scaling_v1"
SHAPES = (
    (512, 512),
    (512, 768),
    (768, 512),
    (512, 1024),
    (1024, 512),
    (768, 768),
    (768, 1024),
    (1024, 768),
    (1024, 1024),
    (896, 1344),
    (1344, 896),
    (1024, 1536),
    (1536, 1024),
    (1024, 2048),
    (2048, 1024),
    (1536, 1536),
    (1536, 2048),
    (2048, 1536),
    (2048, 2048),
    (1024, 4096),
)


def config(index: int, scales: tuple[float, ...] = (1.0,) * CHANNELS) -> ModelConfig:
    width, depth, source, condition = (SIZES + PROJECTION_SIZES)[index]
    return ModelConfig(width, depth, 64, 4 * width, condition, source, 2, scales)


def build(
    index: int, scales: tuple[float, ...] = (1.0,) * CHANNELS
) -> tuple[AyUpscaler, ModelEMA, torch.optim.AdamW]:
    torch.manual_seed(712)
    model = AyUpscaler(config(index, scales)).to(device="cuda", memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=0.995, warmup_updates=100)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.05, fused=True
    )
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    return model, ema, optimizer


def objective(
    model: AyUpscaler, source: torch.Tensor, residual: torch.Tensor, hff: torch.Tensor
) -> torch.Tensor:
    """Standardized [1,48,h,w] source, [1,48,2h,2w] residual and [1] HFF in [0,1] to scalar flow MSE."""
    noise = torch.randn_like(residual)
    sigma = torch.randn(1, device="cuda").sigmoid()
    noisy = residual.lerp(noise, sigma[:, None, None, None])
    mask = torch.rand(1, device="cuda") >= 0.1
    with torch.autocast("cuda", torch.bfloat16):
        velocity = model(noisy, sigma, source, hff, mask)
    return (velocity.float() - (noise - residual)).square().mean()


def fake(model: AyUpscaler, height: int, width: int) -> torch.Tensor:
    """Synthetic single RGBA pair at pixel height and width to scalar loss."""
    source = torch.randn((1, 48, height // 16, width // 16), device="cuda")
    residual = torch.randn((1, 48, height // 8, width // 8), device="cuda")
    return objective(model, source, residual, torch.ones(1, device="cuda"))


def update(model: AyUpscaler, ema: ModelEMA, optimizer: torch.optim.AdamW) -> torch.Tensor:
    """Return pre-clip scalar gradient norm."""
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    ema.update(model)
    return norm


def prepare(model: AyUpscaler) -> None:
    torch._logging.set_logs(recompiles=True)
    model.compile_blocks()
    square = 1024 if model.config.width <= 896 else 512
    for height, width in [(512, 768), (768, 512), (square, square)]:
        fake(model, height, width).backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print("warm complete", flush=True)


def checkpoint_count(index: int, tokens: int) -> int:
    """Limit saved activations according to token count."""
    width, depth, _, _ = (SIZES + PROJECTION_SIZES)[index]
    budget = 19 if width <= 896 else (14 if width <= 1088 else 9 if width <= 1216 else 5)
    maximum = int(budget * 2**30 / (tokens * width * 70))
    return max(0, depth - maximum)


def schedule(fraction: float) -> tuple[int, float]:
    """Match the planned seven-rank batch and double it partway through."""
    accumulation = 1 if fraction < 0.4 else 2
    rate = 8e-4 * accumulation**0.5 * min(1.0, max(1e-3, fraction / 0.05), 2 * (1 - fraction))
    return 7 * accumulation, rate
