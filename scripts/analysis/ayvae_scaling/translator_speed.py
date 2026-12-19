"""Warm batch-one latency from normalized FLUX.2 codes to 1024² pixels."""

import argparse
import statistics
import time
from collections.abc import Callable

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import TEACHER, write_json
from stdev.pipelines.ayvae.translator import ROOT, align, restore, run, sample
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE
from stdev.weights import WEIGHTS_BY_NAME, weight_path


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", action="store_true")
    compact = parser.parse_args().compact
    source = torch.tensor(np.load(ROOT / "axis0.npy", mmap_mode="r")[:1], device="cuda").float()
    results = {}

    def measure(name: str, action: Callable[[], torch.Tensor]) -> None:
        """Measure a synchronized callable returning finite CUDA latents or pixels."""
        times = []
        for trial in range(15):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = action()
            torch.cuda.synchronize()
            if trial >= 5:
                times.append(1000 * (time.perf_counter() - start))
        assert result.isfinite().all()
        results[name] = dict(ms=times, median=statistics.median(times), mean=statistics.mean(times))
        print(name, results[name]["median"], results[name]["mean"], flush=True)

    for name, path in [
        ("small", WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory),
        ("full", weight_path("flux2_vae").parent),
    ]:
        native = Flux2VAE(str(path), dtype=torch.bfloat16)
        measure(name, lambda native=native: native.decode(source[:, :, None]))
        del native
    wit = SteppeRGBAVAE(EXPORTS_DIRECTORY / "steppe_rgba_vae_wit_v1_bf16.safetensors").model
    high = SteppeRGBAVAE(TEACHER).model.rgb
    alpha = wit.encode_alpha(torch.ones((1, 1, 1024, 1024), device="cuda"))
    zero = torch.zeros(1, device="cuda")
    mask = zero.bool()
    guidance = zero + 1

    def medium(rgb: torch.Tensor) -> torch.Tensor:
        """Raw [1,32,128,128] Ay codes to unit scale [1,4,1024,1024] RGBA."""
        return wit.decode(torch.cat([rgb[:, :, None], alpha], 1))

    cases = [("quality", 4), ("quality", 1), ("rf", 1), ("100", 1), ("20", 1)]
    if compact:
        cases = [("q012warmreg", 1), ("q012warmflow", 1), ("q012warmflow", 2), ("q012warmflow", 4)]
    for name, calls in cases:
        model, stats = restore(run(name) / "final.safetensors")
        model.to(dtype=torch.bfloat16, memory_format=torch.channels_last)

        def translate() -> torch.Tensor:
            """Return raw [1,32,128,128] Ay RGB codes from cached FLUX source."""
            base = align(source, stats)
            noise = (
                torch.zeros_like(base) if compact or name == "quality" else torch.randn_like(base)
            )
            residual = sample(model, source, base, noise, zero, mask, guidance, calls=calls)
            return (base + residual * stats["std"]) * stats["scale"] + stats["center"]

        tag = f"{name}_{calls}"
        if calls == 4:
            latent = translate()
            measure("medium", lambda: medium(latent))
            measure("high_rgb", lambda: high.decode(latent[:, :, None]))
        if calls == 4 or compact:
            measure(tag + "_high_rgb", lambda: high.decode(translate()[:, :, None]))
        measure(tag, translate)
        measure(tag + "_medium", lambda: medium(translate()))
    write_json(
        ANALYSIS_OUTPUTS_DIRECTORY
        / "ayvae_flux_v1"
        / ("compact_speed.json" if compact else "speed.json"),
        results,
    )


if __name__ == "__main__":
    main()
