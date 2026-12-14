"""Verify the repeated affine transform, then compare inference throughput."""

import argparse
import time

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, RESEARCH_DIRECTORY


def compare_backward(first: torch.nn.Module, second: torch.nn.Module) -> None:
    for factor in (1, 2, 4, 8):

        def test(layer: torch.nn.Module, z: torch.Tensor, data: torch.Tensor) -> list[torch.Tensor]:
            """[B,32,h,w] latent and [B,C,H,W] features to output and all derivatives."""
            z = z.detach().requires_grad_()
            data = data.detach().requires_grad_()
            y = layer(data, z)
            assert y.is_contiguous(memory_format=torch.channels_last)
            gradients = torch.autograd.grad(y.square().mean(), (z, data, *layer.parameters()))
            return [y, *gradients]

        z = torch.randn(2, 32, 9, 11).to(memory_format=torch.channels_last)
        x = torch.randn(2, 128, 9 * factor, 11 * factor).to(memory_format=torch.channels_last)
        for actual, expected in zip(test(first, z, x), test(second, z, x), strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
        print("backward", factor, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=["original", "broadcast", "zero", "both"])
    options = parser.parse_args()
    torch.manual_seed(48)
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0082.py")
    state = torch.load(
        run.directory() / "checkpoints" / "model.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    reference = run.build().eval().to(memory_format=torch.channels_last)
    reference.load_state_dict(state)

    def candidate(tag: str) -> torch.nn.Module:
        if tag == "original":
            return reference
        module = (
            load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0088.py")
            if tag in {"broadcast", "both"}
            else run
        )
        model = module.build().eval().to(memory_format=torch.channels_last)
        for name, layer in model.named_modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.padding_mode = (
                    reference.get_submodule(name).padding_mode if tag == "broadcast" else "zeros"
                )
        model.load_state_dict(state)
        return model

    data = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")
    images = torch.from_numpy(data[350:351].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
    if options.gpu is None:
        optimized = candidate("broadcast")
        compare_backward(reference.decoder.norm_out, optimized.decoder.norm_out)
        with torch.no_grad():
            x = images[..., :248, :264].contiguous(memory_format=torch.channels_last)
            latents = reference.posterior(x)[0]
            direct = reference.reconstruct(latents)
            broadcast = optimized.reconstruct(latents)
            print("full maximum", float((direct - broadcast).abs().max()))
            torch.testing.assert_close(direct, broadcast, rtol=0.0, atol=2e-5)
        return
    with torch.inference_mode():
        model = candidate(options.gpu).to(device="cuda", dtype=torch.bfloat16)
        x = images.cuda().bfloat16()
        z = model.posterior(x)[0].bfloat16()

        def time_call(encode: bool) -> tuple[torch.Tensor, float, float]:
            """Return [1,C,H,W] raw mode or RGB and its median latency and peak allocation."""

            def call() -> torch.Tensor:
                """[1,32,128,128] raw mean or [1,3,1024,1024] raw RGB."""
                return model.posterior(x)[0] if encode else model.reconstruct(z)

            for _ in range(5):
                call()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timers = []
            for _ in range(20):
                before = time.monotonic()
                result = call()
                torch.cuda.synchronize()
                timers.append(time.monotonic() - before)
            return result, float(np.median(timers)) * 1e3, torch.cuda.max_memory_allocated() / 1e6

        _, enc, mem1 = time_call(True)
        y, dec, mem2 = time_call(False)
        psnr = -10 * torch.log10(((y.float().clamp(-1, 1) - x.float()) / 2).square().mean())
        print(options.gpu, enc, dec, mem1, mem2, float(psnr), flush=True)


if __name__ == "__main__":
    main()
