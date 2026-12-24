"""Test crop supervision with full native context, including true frame edges and gradient routing."""

import sys
from dataclasses import replace

import torch
from torch import Tensor
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from multiscale_v1 import crop_spatial
from supported_v1 import supported_crop


def geometry(stride: int) -> None:
    """Check the supervised interior and Jacobian against a full-frame 5×5 convolution."""
    kernel = torch.randn(3, 4, 5, 5, dtype=torch.float64)

    def render(codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Local and full [B,4,h,w] arrays with pixel offsets [B,2] to signed RGB [B,3,H,W]."""
        projected = functional.conv2d(codes, kernel, padding=2)
        biased = projected + frame.mean((1, 2, 3), keepdim=True)
        return functional.interpolate(biased, scale_factor=stride, mode="nearest")

    shape = (5, 4, 512 // stride, 768 // stride)
    frame = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    for height, width in ((256, 256), (256, 512), (512, 512), (512, 768)):
        y, x = 512 - height, 768 - width
        starts = torch.tensor([[0, 0], [0, x], [y, 0], [y, x], [y // 2, x // 2]])
        full = render(frame, frame, starts * 0)
        expected = crop_spatial(full, starts, height, width, 1)
        desired = torch.randn_like(expected)
        (reference,) = torch.autograd.grad((expected * desired).mean(), frame)
        inputs = crop_spatial(frame, starts, height // stride, width // stride, stride)
        actual = supported_crop(render, inputs, frame, starts, stride, 64)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        (gradient,) = torch.autograd.grad((actual * desired).mean(), frame)
        torch.testing.assert_close(gradient, reference, atol=1e-12, rtol=1e-12)
        print("matched geometry", stride, height, width, flush=True)


@torch.inference_mode()
def decoder(number: int) -> None:
    """Compare each deployed model to a supported crop covering the full spatial extent."""
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    basis = {"transport_v2": "transport", "bridge_v1": "bridge"}.get(plan.architecture, "direct")
    options = dict(plan.options, basis=basis, margin=64)
    trial = replace(
        plan, number=9120 + number, architecture="supported_v1", initial=number, options=options
    )
    model = trial.build().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    stride = model.stride
    codes = torch.randn(2, 24 if stride == 16 else 32, 192 // stride, 256 // stride)
    codes = codes.contiguous(memory_format=torch.channels_last)
    offsets = torch.tensor([[0, 0], [64, 128]])
    region = crop_spatial(codes, offsets, 128 // stride, 128 // stride, stride)
    torch.manual_seed(917)
    expected = crop_spatial(model.decode(codes) * 2 - 1, offsets, 128, 128, 1)
    torch.manual_seed(917)
    actual = model.decode_crop(region, codes, offsets)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
    print(number, basis, "support", float((actual - expected).abs().max()), flush=True)


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(1229)
    for stride in (8, 16):
        geometry(stride)
    for number in (60, 67, 44, 45, 32, 33, 56, 57):
        decoder(number)


if __name__ == "__main__":
    main()
