"""Check zero-residual transfer to a High decoder with direct native conditioning."""

import sys
from dataclasses import replace

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.taiga.streamed import decode_streamed

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))


def check(number: int) -> None:
    """Compare the actual source weights, then probe every new connection before a CUDA trial."""
    parent = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    plain = replace(parent, number=9998, initial=number)
    wider = replace(
        plain, network=parent.network | dict(native_skip=True), architecture="transport_v3"
    )
    original = plain.build().eval().to(memory_format=torch.channels_last)
    model = wider.build().eval().to(memory_format=torch.channels_last)
    stride = model.stride
    frame = torch.randn(1, model.align.in_channels, 288 // stride, 352 // stride).contiguous(
        memory_format=torch.channels_last
    )
    local = frame[:, :, 64 // stride : 192 // stride, 64 // stride : 192 // stride].contiguous(
        memory_format=torch.channels_last
    )
    origins = torch.full((len(frame), 2), 64, dtype=torch.long)
    with torch.no_grad():
        torch.manual_seed(1219)
        expected = original.decode_crop(local, frame, origins)
        torch.manual_seed(1219)
        initial = model.decode_crop(local, frame, origins)
        difference = (initial - expected).abs().max().item()
        torch.testing.assert_close(initial, expected, rtol=1e-4, atol=1e-5)
        del original
    pixels = model.decode_crop(local, frame, origins)
    pixels.square().mean().backward()
    paths = []
    for name, p in model.named_parameters():
        if p.requires_grad and (p.grad is None or not p.grad.isfinite().all()):
            raise ValueError(name)
        if name.startswith("rgb.") and name.endswith(
            ("conv_in.weight", "conv_y.weight", "conv_b.weight")
        ):
            if p.grad[:, 32:].abs().max() == 0 or p[:, 32:].detach().abs().max() != 0:
                raise ValueError(f"Invalid initialization or gradient in {name}")
            paths.append(p)
    if len(paths) != 51:
        raise ValueError(len(paths))
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for parameter in paths:
            parameter[:, 32:].normal_(0, 1e-3)
        noise = torch.randn(len(frame), 32, 288 // 8, 352 // 8)
        whole = model.decode(frame, noise=noise)
        tiled = model.decode(frame, core=128, noise=noise)
        streamed = decode_streamed(model, frame, 128, "cpu", noise)
        for target in (tiled, streamed):
            torch.testing.assert_close(target, whole, rtol=2e-4, atol=3e-5)
        print(
            number,
            "inputs",
            len(paths),
            "initial",
            difference,
            "tile",
            (tiled - whole).abs().max().item(),
            "offload",
            (streamed - whole).abs().max().item(),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(12)
    torch.manual_seed(8164)
    check(56)
    check(57)
