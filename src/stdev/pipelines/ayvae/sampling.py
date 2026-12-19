"""AR11 benchmark sampler for the 48-channel upscaler."""

from collections.abc import Callable

import torch
import torch.nn.functional as functional

from stdev.pipelines.ayvae.model import AyUpscaler


def sample(
    model: AyUpscaler,
    raw: torch.Tensor,
    stats: dict[str, torch.Tensor],
    positions: torch.Tensor | None = None,
    *,
    calls: int = 4,
    hff_value: float | torch.Tensor | None = None,
    guidance: float = 1.0,
    shift: float = 1.25,
    correction: float = 0.55,
    initial_noise: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Raw [B,48,H,W] low, [1,48,1,1] statistics, optional noise slots [B] in [0,7] to [B,48,2H,2W] high.

    hff_value is null, a scalar or a [B] vector in [0,1]. Guidance uses null HFF as the negative.
    initial_noise maps a standard Gaussian FP32 [B,48,2H,2W] to the same shape and dtype.
    """
    if calls < 1 or shift <= 0:
        raise ValueError("Sampling requires positive calls and shift")
    source = (raw - stats["center"]) / stats["scale"]
    base = functional.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
    generator = torch.Generator(device="cuda").manual_seed(0)
    count = len(raw) if positions is None else 8
    residual = torch.cat(
        [
            torch.randn((count, c, *base.shape[-2:]), device="cuda", generator=generator)
            for c in (32, 16)
        ],
        1,
    )
    if positions is not None:
        residual = residual[positions]
    if initial_noise is not None:
        residual = initial_noise(residual).clone()
    if guidance != 1 and hff_value is None:
        raise ValueError("Guidance requires a positive HFF condition")
    hff = torch.as_tensor(
        0 if hff_value is None else hff_value, device=raw.device, dtype=torch.float32
    ).expand(len(raw))
    mask = torch.full_like(hff, hff_value is not None, dtype=torch.bool)
    source = source.bfloat16()
    times = torch.linspace(1.0, 0.0, calls + 1, device="cuda")
    times = shift * times / (1 + (shift - 1) * times)
    previous = previous_delta = None
    for time, delta in zip(times[:-1], times.diff(), strict=True):
        latent = residual.bfloat16()
        sigma = time.expand(len(raw))
        if hasattr(model.conditioning, "guidance_projection"):
            if calls != 1:
                raise ValueError("RF student requires one call")
            velocity = model(
                latent, sigma, source, hff, mask, torch.full_like(hff, guidance)
            ).float()
        else:
            velocity = model(latent, sigma, source, hff, mask).float()
            if guidance != 1:
                negative = model(
                    latent, sigma, source, torch.zeros_like(hff), torch.zeros_like(mask)
                ).float()
                velocity = negative + guidance * (velocity - negative)
        estimate = (
            velocity
            if previous is None
            else velocity + correction * (delta / previous_delta) * (velocity - previous)
        )
        residual += delta * estimate
        previous = velocity
        previous_delta = delta
    return base * stats["scale"] + stats["center"] + residual * stats["residual"]
