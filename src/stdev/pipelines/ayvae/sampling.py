"""AR11 benchmark sampler for the 48-channel upscaler."""

import torch
import torch.nn.functional as functional

from stdev.pipelines.ayvae.model import AyUpscaler


def sample(
    model: AyUpscaler,
    raw: torch.Tensor,
    stats: dict[str, torch.Tensor],
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Raw [B,48,64,64] low, [1,48,1,1] statistics, optional noise slots [B] in [0,7] to [B,48,128,128] high."""
    source = (raw - stats["center"]) / stats["scale"]
    base = functional.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
    generator = torch.Generator(device="cuda").manual_seed(0)
    count = len(raw) if positions is None else 8
    residual = torch.cat(
        [torch.randn((count, c, 128, 128), device="cuda", generator=generator) for c in (32, 16)], 1
    )
    if positions is not None:
        residual = residual[positions]
    hff = torch.zeros(len(raw), device="cuda")
    source = source.bfloat16()
    times = torch.linspace(1.0, 0.0, 5, device="cuda")
    times = 1.25 * times / (1 + 0.25 * times)
    previous = previous_delta = None
    for time, delta in zip(times[:-1], times.diff(), strict=True):
        velocity = model(
            residual.bfloat16(), time.expand(len(raw)), source, hff, hff.bool()
        ).float()
        estimate = (
            velocity
            if previous is None
            else velocity + 0.55 * (delta / previous_delta) * (velocity - previous)
        )
        residual += delta * estimate
        previous = velocity
        previous_delta = delta
    return base * stats["scale"] + stats["center"] + residual * stats["residual"]
