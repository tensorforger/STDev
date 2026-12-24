"""Test progressive halo removal on non-square images, changed weights and partial edge tiles."""

import torch
from torch import Tensor

from stdev.pipelines.taiga.direct import Direct
from stdev.pipelines.taiga.readout import readout
from stdev.pipelines.vae.decoder import Architecture, Pyramid
from stdev.pipelines.vae.model import LocalKVAE


def compare(name: str, expected: Tensor, actual: Tensor) -> None:
    """Compare [B,3,H,W] nominal unit FP32 outputs at all positions including seams."""
    delta = (actual - expected).abs()
    print(name, "max", float(delta.max()), "mean", float(delta.mean()), flush=True)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=1e-5)


def direct(source: str, kind: str, **settings: object) -> None:
    """Verify conditioning and all three subpixel upsampling paths."""
    model = Direct(source, kind, 64, 4, 32, 16, context=32, **settings)
    model.eval().to(memory_format=torch.channels_last)
    codes = torch.randn(1, 24 if source == "h3" else 32, 688 // model.stride, 816 // model.stride)
    whole = model.decode(codes)
    tiled = model.decode(codes, core=256, destination="cpu")
    compare(f"{source} {kind} {settings}", whole, tiled)


def final_layers() -> None:
    """Test the windowed RGB projection and the deeper four-stage readout."""
    high = LocalKVAE(tiny=True).decoder
    medium = Pyramid(Architecture(64, 4, 32, 16), inputs=4, outputs=3)
    medium.condition.weight.normal_(0, 0.05)
    codes = torch.randn(1, 4, 86, 102)
    for model in (high, medium):
        model.eval().to(memory_format=torch.channels_last)
        full = readout(model, codes, 0, None)
        for size in (192, 384):
            tiled = readout(model, codes, size, None)
            compare(type(model).__name__ + f" {size}", full, tiled)


@torch.inference_mode()
def main() -> None:
    torch.manual_seed(143)
    torch.set_num_threads(8)
    final_layers()
    for source in ("h3", "flux"):
        direct(source, "window", condition=True)
        direct(source, "window")
        direct(source, "conv")
        direct(source, "preview")
        direct(source, "preview", direct=True, mid_depth=1)
        direct(
            source, "preview", kernel=5, mid_depth=2, fine_depth=1, native_depth=2, native_width=64
        )


if __name__ == "__main__":
    main()
