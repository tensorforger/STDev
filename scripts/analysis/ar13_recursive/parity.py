"""Compare the differentiable route with the original samplers on identical inputs."""

import sys

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from crops_v1 import enlarge as crop_upscale
from crops_v1 import translate as crop_translate
from inputs import AXIS, filename
from routes import FrozenAy, Translation, Upscale, initial_translator, initial_upscaler

from stdev.pipelines.ayvae.sampling import sample as enlarge
from stdev.pipelines.ayvae.translator import align, sample


@torch.inference_mode()
def main() -> None:
    decoder = FrozenAy()
    for name, calls in [("h3image", 1), ("flux2", 4), ("ming", 1), ("sdxl", 4)]:
        t = Translation(initial_translator(name, calls))
        x = torch.tensor(
            np.load(filename(AXIS, name, 512), mmap_mode="r")[:2], device="cuda"
        ).float()
        b = align(x, t.stats)
        zeros = torch.zeros(2, device="cuda")
        n = torch.randn_like(b)
        n[:, 32:] = 0
        residual = sample(t.model, x, b, n, zeros, zeros.bool(), zeros + 1, calls)
        raw = (b + residual * t.stats["std"]) * t.stats["scale"] + t.stats["center"]
        with torch.autocast("cuda", torch.bfloat16):
            result = t(x, n)
        torch.testing.assert_close(result, raw)
        with torch.autocast("cuda", torch.bfloat16):
            local = crop_translate(t, x, n, torch.zeros(2, 2, device="cuda", dtype=torch.long))
        print("translator crop", name, (local - raw).abs().mean().item())
        torch.testing.assert_close(local, raw, atol=0.0, rtol=0.0)
        print(name, calls, "exact", torch.equal(raw, result))
        result = decoder.complete(result)
    for size in [20, 100, 500]:
        u = Upscale(initial_upscaler(size))
        n = torch.randn(2, 48, 128, 128, device="cuda")
        ref = enlarge(u.model, result, u.stats, calls=1, initial_noise=lambda z: n)
        with torch.autocast("cuda", torch.bfloat16):
            out = u(result, n)
        print(size, "error", (out - ref).abs().mean().item(), (out - ref).abs().max().item())
        torch.testing.assert_close(out, ref)
        local = crop_upscale(u, result, n, torch.zeros(2, 2, device="cuda", dtype=torch.long))
        print("upscale crop", size, (local - ref).abs().mean().item())
        torch.testing.assert_close(local, ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(
            decoder(out), decoder.pair.rgb.decode(out[:, :32, None]) * 2 - 1, atol=1e-6, rtol=1e-6
        )


main()
