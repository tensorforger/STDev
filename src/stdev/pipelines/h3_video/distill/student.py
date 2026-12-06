"""Initialization and sampling of one-step and multistep H3 video students."""

import torch
from torch import nn

from stdev.paths import TRAINING_RUNS_DIRECTORY
from stdev.pipelines.h3_video.model import (
    H3VideoUpscalerTransformer,
    ModelConfig,
    SamplerConfig,
    pad_source,
    upscale,
)
from stdev.pipelines.h3_video.pretrain.config import RESIDUAL_MEAN, RESIDUAL_STD

TEACHER = TRAINING_RUNS_DIRECTORY / "h3_video_pretrain_1gpu_v1/checkpoints/checkpoint_000105670.pt"
RUN_NAME = "h3_video_distill_1gpu_v1"


class H3VideoStudentTransformer(H3VideoUpscalerTransformer):
    """H3 video upscaler with a learned guidance scale for a single sigma-one forward."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config, RESIDUAL_MEAN, RESIDUAL_STD)
        projection = self.conditioning._make_projection(config.condition_dim)
        nn.init.zeros_(projection[-1].weight)
        nn.init.zeros_(projection[-1].bias)
        self.conditioning.guidance_projection = projection


class H3VideoMultistepStudentTransformer(H3VideoStudentTransformer):
    """Guidance-conditioned reflow student trained on the 1–4 step uniform Euler grids."""


def from_final_raw(
    student: bool, device: torch.device, *, multistep: bool = False
) -> H3VideoUpscalerTransformer:
    """Load all original parameters and residual buffers from the final raw fp32 checkpoint."""
    checkpoint = torch.load(TEACHER, mmap=True, map_location="cpu", weights_only=True)
    if (
        checkpoint["state"]["step"] != 105670
        or checkpoint["architecture"] != "H3VideoUpscalerTransformer"
    ):
        raise ValueError("Unexpected pretrain checkpoint")
    config = ModelConfig(**checkpoint["model_config"])
    if student:
        model = (
            H3VideoMultistepStudentTransformer(config)
            if multistep
            else H3VideoStudentTransformer(config)
        )
        extra = {
            key for key in model.state_dict() if key.startswith("conditioning.guidance_projection.")
        }
        missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
        if set(missing) != extra or unexpected:
            raise ValueError((missing, unexpected))
    else:
        model = H3VideoUpscalerTransformer(config, RESIDUAL_MEAN, RESIDUAL_STD)
        model.load_state_dict(checkpoint["model"])
    return model.to(device)


@torch.no_grad()
def single_step(
    model: H3VideoStudentTransformer,
    source: torch.Tensor,
    frames: int,
    spatial: bool = True,
    hff: float | None = None,
    guidance: float = 1.0,
    seed: int = 0,
) -> torch.Tensor:
    """Map [B,24,T,h,w] normalized latents to [B,24,frames,s*h,s*w], s=2 for spatial upscaling."""
    scale = 2 if spatial else 1
    height, width = source.shape[-2:]
    source = pad_source(source.float(), spatial)
    batch, channels, _, padded_height, padded_width = source.shape
    noise = torch.randn(
        (batch, channels, frames, scale * padded_height, scale * padded_width),
        generator=torch.Generator(device=source.device).manual_seed(seed),
        device=source.device,
    )
    ones = torch.ones(batch, device=source.device)
    with torch.autocast("cuda", torch.bfloat16):
        velocity = model(
            noise.bfloat16(),
            ones,
            source.bfloat16(),
            ones * (hff or 0),
            torch.full_like(ones, hff is not None, dtype=torch.bool),
            ones * guidance,
        )
    return model.from_residual(noise - velocity.float(), source)[
        ..., : scale * height, : scale * width
    ]


def multistep_upscale(
    model: H3VideoMultistepStudentTransformer,
    source: torch.Tensor,
    frames: int,
    steps: int,
    spatial: bool = True,
    hff: float | None = None,
    guidance: float = 1.0,
    seed: int = 0,
) -> torch.Tensor:
    """Map normalized [B,24,t,h,w] source to [B,24,frames,s*h,s*w] using the trained uniform Euler grid."""
    if steps not in (1, 2, 3, 4):
        raise ValueError("The multistep student supports 1, 2, 3, or 4 Euler steps")
    return upscale(
        model,
        source,
        frames,
        SamplerConfig(steps=steps, shift=1.0, noise_scale=1.0),
        hff=hff,
        seed=seed,
        spatial=spatial,
        guidance=guidance,
    )
