"""Check FP8 conversion, gate addition, calibration, replay and tiled rendering on training images."""

import argparse
import os
import sys

import torch
import triton
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.float8 import Dense, Peaks, add, convert_kernel, multiplier
from stdev.vaes.taiga import TaigaDecoder


@torch.inference_mode()
def operations(device: str) -> None:
    """Test exact casts and scaled projections, including non-square and clipped inputs."""
    torch.manual_seed(5421)
    values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16)
    values[~values.isfinite()] = 0
    limits = torch.tensor([-490.0, -448.0, 448.0, 490.0], dtype=torch.bfloat16)
    samples = torch.cat((values, limits)).to(device=device)
    if device == "cuda":
        random = torch.randn(52000, device=device, dtype=torch.bfloat16)
        samples = torch.cat(
            (samples, random, torch.linspace(-9.0, 9.0, 4051, device=device, dtype=torch.bfloat16))
        )
    scale = 64.0
    samples[:260].div_(scale)
    converted = torch.empty_like(samples, dtype=torch.float8_e4m3fn)
    convert_kernel[(triton.cdiv(samples.numel(), 2048),)](
        samples, converted, scale, samples.numel(), 2048
    )
    expected = samples.float().mul(scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    torch.testing.assert_close(converted.float(), expected.float(), atol=0, rtol=0)
    for bad in (0.0, float("inf"), -1.0, float("nan")):
        try:
            multiplier(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid activation peak accepted")
    for c, d in ((128, 384), (512, 128)):
        dense = nn.Linear(c, d, device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        probe = Peaks(dense)
        handle = dense.register_forward_pre_hook(probe)
        x = torch.randn(2, 8, 16, c, device=device, dtype=torch.bfloat16)
        dense(x)
        dense(x * 2)
        handle.remove()
        assert probe.activation.item() == 2 * x.abs().amax().item()
        scale = multiplier(probe.activation.item())
        weight = multiplier(probe.weight.item())
        converted_layer = Dense(dense, scale, weight)
        if device == "cpu":
            indices = torch.randint(0, 256, x.shape)
            x = values[indices] / scale
        pred = converted_layer(x)
        reference = torch._scaled_mm(
            (x.flatten(0, 2).float() * scale).clamp(-448, 448).to(torch.float8_e4m3fn),
            (dense.weight.float() * weight).clamp(-448, 448).to(torch.float8_e4m3fn).T,
            torch.full((1,), 1 / scale, device=device),
            torch.full((1,), 1 / weight, device=device),
            bias=dense.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        torch.testing.assert_close(pred.view(-1, d), reference, atol=0, rtol=0)
        if device == "cuda":
            gate = torch.randn(2, 6 * c, device=device, dtype=torch.bfloat16)
            branch = torch.randn_like(x)
            for part in (2, 5):
                fused = add(x, branch, gate, part)
                expected = x + branch * gate.view(2, 1, 1, 6, c)[:, :, :, part, :]
                torch.testing.assert_close(fused, expected, rtol=0, atol=0)
    print("Projection arithmetic checked", device, flush=True)


@torch.inference_mode()
def package(number: int) -> None:
    """Compare fixed, tiled and captured paths on out-of-calibration native training means."""
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/ar12_taiga"))
    from check_compact import PHASE, inputs, load_run

    trial = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    folder = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "packages" / trial.name
    (path,) = folder.glob("*.safetensors")
    frames = inputs(trial)
    model = TaigaDecoder(path)
    if model.metadata["architecture"] == "direct":
        try:
            model.float8(frames[:2])
        except ValueError:
            print(number, "direct path rejected", flush=True)
            return
        raise AssertionError("Direct decoder should not have a flow predictor")
    base = model.accelerated()
    state = torch.cuda.get_rng_state()
    fast = base.float8(frames[:4])
    torch.testing.assert_close(torch.cuda.get_rng_state(), state)
    second = base.float8(frames[:4])
    assert fast.projection_scales == second.projection_scales
    assert fast.accelerated() is fast
    del second
    assert all(not layer._forward_pre_hooks for layer in base.modules())
    for height, width in ((1024, 1024), (608, 720)):
        image = (
            frames[5:6, :, : height // model.stride, : width // model.stride].contiguous().cuda()
        )
        seed = 917
        reference = base.decode(image, seed=seed)
        eager = fast.decode(image, seed=seed)
        captured = fast.capture(image)
        first = captured(image, seed=seed)
        _ = captured(image, seed=918)
        again = captured(image, seed=seed)
        torch.testing.assert_close(first, again, atol=0, rtol=0)
        torch.testing.assert_close(first, eager, atol=1e-5, rtol=0)
        different = (first - reference).float() * 255
        rms = different.square().mean().sqrt().item()
        if not rms < 5 or not torch.isfinite(eager).all():
            raise ValueError((number, height, rms))
        offloaded = fast.decode(image, core=384, seed=seed, offload_tokens=True, destination="cpu")
        error = (eager.cpu() - offloaded).abs().mul(255)
        if not error.mean() < 2 or not torch.isfinite(error).all():
            raise ValueError((number, height, error.mean().item()))
        print(
            number,
            height,
            width,
            "scales",
            len(fast.projection_scales),
            "FP8 RMS",
            rms,
            "tile MAE",
            error.mean().item(),
            "max",
            error.max().item(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="*")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu and os.environ.get("TRITON_INTERPRET") != "1":
        parser.error("Enable TRITON_INTERPRET=1 on CPU")
    if args.cpu and args.numbers:
        parser.error("Use CUDA for packages")
    operations("cpu" if args.cpu else "cuda")
    for n in args.numbers:
        package(n)
