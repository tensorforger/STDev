"""Verify a twofold predictor expansion on staggered windows, including distinct gradients."""

import argparse
import sys

import torch
from torch import Tensor, nn

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from interface import Plan
from transport_v2 import Trainable
from transport_v6 import initialize


def velocity(model: Trainable, codes: Tensor, noise: Tensor) -> Tensor:
    """One conditional prediction at 0.5 on [B,C,h,w] native means and [B,32,H/8,W/8] noise."""
    times = torch.full((len(noise),), 0.5, device=codes.device)
    return model.velocity(noise, times, model.base(codes), model.guidance(model.context(codes)))


def check(source: str, trained: int | None) -> None:
    width, hidden = (576, 2304) if trained else (128, 256)
    settings = (
        dict(readout="high", depth=16, context=320, calls=4)
        if trained
        else dict(readout="medium", depth=4, context=64, calls=2)
    )
    plan = Plan(
        9999,
        source,
        "widen",
        architecture="transport_v6",
        network=dict(width=2 * width, hidden=2 * hidden, **settings),
        initial=trained or 9998,
        effort=settings["readout"],
        options=dict(double_width=True, gradient_calls=1),
    )
    if trained:
        parent = Plan(9998, source, "parent", architecture="transport_v2", initial=trained).build()
        large = plan.build()
    else:
        parent = Trainable(source, width=width, hidden=hidden, **settings)
        with torch.no_grad():
            for layer in parent.predictor.modules():
                if isinstance(layer, (nn.Linear, nn.Conv2d)) and layer.weight.abs().max() == 0:
                    layer.weight.normal_(std=0.025)
        large = plan.build(False)
        initialize(large, parent.state_dict(), plan)
    parent.eval().to(memory_format=torch.channels_last)
    large.eval().to(memory_format=torch.channels_last)
    channels = 24 if source == "h3" else 32
    factor = large.stride
    batch = 1 if trained else 2
    h, w = (160, 256) if trained else (352, 464)
    codes = torch.randn(batch, channels, h // factor, w // factor).contiguous(
        memory_format=torch.channels_last
    )
    noise = torch.randn(batch, 32, h // 8, w // 8)
    with torch.no_grad():
        reference = velocity(parent, codes, noise)
    actual = velocity(large, codes, noise)
    rms = (actual.detach() - reference).square().mean().sqrt().item()
    if rms > 1e-4 or not actual.isfinite().all():
        raise AssertionError((source, trained, rms))
    projection = large.predictor.blocks[0].qkv.weight
    direction = torch.randn_like(actual)
    (gradient,) = torch.autograd.grad((actual * direction).mean(), projection)
    first, second = gradient.unflatten(0, (3, 2, width)).unbind(1)
    separation = (first - second).norm() / first.norm()
    if not 0.001 < separation < 10:
        raise AssertionError((source, trained, separation))
    with torch.no_grad():
        reference = parent.decode(codes, noise=noise)
        actual = large.decode(codes, noise=noise)
        tile = large.decode(codes, core=128, noise=noise)
        difference = (actual - reference).abs()
        maximum = difference.amax().item()
        tile_max = (actual - tile).abs().amax().item()
        if difference.square().mean().sqrt() > 1e-4 or maximum > 0.002:
            raise AssertionError((source, trained, maximum))
        torch.testing.assert_close(actual, tile, rtol=0.0005, atol=0.0001)
        print(
            source,
            trained,
            sum(p.numel() for p in large.parameters()),
            rms,
            float(separation),
            maximum,
            tile_max,
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(77139)
    for source, parent in (("h3", 78), ("flux", 79)):
        check(source, None)
        if args.trained:
            check(source, parent)


if __name__ == "__main__":
    main()
