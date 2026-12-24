"""Check CPU interpretation of the last subpixel layer on partially occupied edge tiles."""

import torch
import triton
from torch import nn

from stdev.pipelines.taiga.fused_preview import Projection
from stdev.pipelines.taiga.fused_rgb import Configuration, Output
from stdev.pipelines.taiga.fused_rgb import projection as selected


@torch.inference_mode()
def check() -> None:
    """Test boundaries and incomplete channel tiles on all three preview layouts."""
    torch.manual_seed(2)
    for scale, channels in [
        (2, 24),
        (2, 32),
        (4, 16),
        (4, 32),
        (4, 48),
        (4, 64),
        (4, 96),
        (8, 128),
    ]:
        conv = nn.Conv2d(channels, 3 * scale**2, 3, padding=1).eval()
        projection = Projection(conv, scale, activate=False, rgb=True)
        features = torch.randn(2, channels, 5, 7).contiguous(memory_format=torch.channels_last)
        expected = torch.pixel_shuffle(conv(features), scale) * 0.5 + 0.5
        torch.testing.assert_close(selected(projection)(features), expected, atol=1e-5, rtol=1e-5)
        for contiguous in (False, True):
            output = Output(
                projection,
                Configuration(
                    32, min(64, triton.next_power_of_2(3 * scale**2)), 32, 2, 2, contiguous
                ),
            )
            rendered = output(features)
            torch.testing.assert_close(rendered, expected, atol=1e-5, rtol=1e-5)
            print(scale, channels, contiguous, float((rendered - expected).abs().max()))
    for channels in (16, 32, 64):
        conv = nn.Conv2d(128, 4 * channels, 3, padding=1).eval()
        hidden = Projection(conv, scale=2)
        features = torch.randn(2, 128, 5, 7).contiguous(memory_format=torch.channels_last)
        expected = torch.nn.functional.silu(torch.pixel_shuffle(conv(features), 2))
        for width in (32, 64):
            output = Output(hidden, Configuration(64, 64, width, 3, 4, False))
            rendered = output(features)
            torch.testing.assert_close(rendered, expected, atol=1e-5, rtol=1e-5)
            print("SiLU", channels, width, float((rendered - expected).abs().max()))


if __name__ == "__main__":
    check()
