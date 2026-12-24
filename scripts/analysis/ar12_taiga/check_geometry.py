"""CPU checks of actual Taiga crop selection, transfer and shared-context tiling."""

import sys

import torch
from torch import Tensor

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from interface import Plan
from multiscale_v1 import crop_spatial
from pyramid_v1 import Pyramid
from spatial_v1 import EnhancedPyramid, decode, initialize
from tile_v1 import decode as simple_decode


def check_pyramid(source: str, kind: str, codes: Tensor) -> None:
    """Check full vs tiled RGB for non-square [1,C,h,w] normalized means on a partial final tile."""
    model = Pyramid(source, kind=kind, width=64, depth=2, middle=32, fine=16, context=32)
    model.eval().to(memory_format=torch.channels_last)
    full = simple_decode(model, codes, core=0)
    tiles = simple_decode(model, codes, core=192)
    torch.testing.assert_close(tiles, full, rtol=0, atol=2e-5)
    print(source, kind, "tile max", (full - tiles).abs().max().item(), flush=True)


def check_global(source: str, kind: str, codes: Tensor) -> None:
    """Check that the new branch starts at zero and tiles correctly after a nonzero update."""
    parameters = dict(width=64, depth=2, middle=32, fine=16, context=32)
    parent = Pyramid(source, **parameters).eval().to(memory_format=torch.channels_last)
    model = EnhancedPyramid(source, global_kind=kind, global_width=64, **parameters)
    model.eval().to(memory_format=torch.channels_last)
    initialize(model, parent.state_dict(), Plan(0, source, "test"))
    torch.testing.assert_close(model(codes), parent(codes), rtol=0, atol=0)
    for parameter in model.adjust.parameters():
        parameter.normal_(0, 0.05)
    whole = decode(model, codes)
    tiles = decode(model, codes, core=192, destination="cpu")
    torch.testing.assert_close(tiles, whole, rtol=0, atol=2e-5)
    origin = torch.tensor([[128, 192]])
    side = 384 // model.stride
    local = crop_spatial(codes, origin, side, side, model.stride)
    crop = model.decode_crop(local, codes, origin).float() * 0.5 + 0.5
    center = crop[..., 128:256, 128:256]
    target = whole[..., 256:384, 320:448]
    torch.testing.assert_close(center, target, rtol=0, atol=2e-5)
    print(
        source,
        kind,
        "crop max",
        (target - center).abs().max().item(),
        "tile max",
        (tiles - whole).abs().max().item(),
        flush=True,
    )


def check_indices() -> None:
    """Verify separate origins within a single minibatch and backward scatter locations."""
    values = torch.randn(4, 24, 16, 20, requires_grad=True)
    origins = torch.tensor([[0, 0], [64, 128], [128, 128], [16, 96]])
    selected = crop_spatial(values, origins, 8, 12, 16)
    reference = torch.stack(
        [
            image[:, y : y + 8, x : x + 12]
            for image, (y, x) in zip(values, (origins // 16).tolist(), strict=True)
        ]
    )
    torch.testing.assert_close(selected, reference, rtol=0, atol=0)
    expected_gradient = torch.autograd.grad(reference.sum(), values)[0]
    actual_gradient = torch.autograd.grad(selected.sum(), values)[0]
    torch.testing.assert_close(expected_gradient, actual_gradient, rtol=0, atol=0)


def main() -> None:
    torch.set_num_threads(3)
    torch.manual_seed(42)
    check_indices()
    with torch.inference_mode():
        for source, stride, channels in (("h3", 16, 24), ("flux", 8, 32)):
            codes = torch.randn((1, channels, 688 // stride, 784 // stride))
            codes = codes.contiguous(memory_format=torch.channels_last)
            for kind in ("conv", "preview", "window"):
                check_pyramid(source, kind, codes)
            for kind in ("statistics", "grid", "attention"):
                check_global(source, kind, codes)


if __name__ == "__main__":
    main()
