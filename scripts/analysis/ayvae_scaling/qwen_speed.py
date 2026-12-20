"""Interleave Qwen and translated RGBA decoding on a single warm GPU."""

import random
import time
from collections import defaultdict

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import TEACHER, write_json
from stdev.pipelines.ayvae.rgba_source import load_source
from stdev.pipelines.ayvae.translator import QWEN_ROOT, align, restore, run, sample
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE


@torch.inference_mode()
def main() -> None:
    native = load_source(False)
    medium = SteppeRGBAVAE(EXPORTS_DIRECTORY / "steppe_rgba_vae_wit_v1_bf16.safetensors")
    high = SteppeRGBAVAE(TEACHER)
    model, stats = restore(run("qwen") / "final.safetensors")
    model.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    cases = {"native": None, "multi_ema_1_0": (high, 1, 0.0)}
    for calls, scale in [
        (1, 0),
        (2, 0),
        (2, 0.5),
        (2, 0.75),
        (2, 1),
        (3, 0),
        (4, 0),
        (4, 0.5),
        (4, 1),
    ]:
        suffix = (
            "_a0_medium_fresh"
            if scale and (calls, scale) != (4, 0.5)
            else "_a0_medium"
            if scale
            else "_medium"
        )
        cases[f"multi_ema_{calls}_{scale}{suffix}"] = (medium, calls, scale)
    path = QWEN_ROOT / "27_0.holdout.npy"
    layers = np.load(path if path.exists() else QWEN_ROOT / "27_0.npy", mmap_mode="r")[:16]
    packed = torch.nn.functional.pixel_unshuffle(
        torch.tensor(layers[:, :16], device="cuda").float(), 2
    )
    axis = torch.tensor(np.load(QWEN_ROOT / "axis0.npy", mmap_mode="r")[:32], device="cuda").float()
    inputs = torch.cat([axis[:8], torch.stack([axis[8:24], packed], 1).flatten(0, 1)])
    order = list(cases)
    rng = random.Random(401)
    torch.cuda.manual_seed(917)
    times = defaultdict(list)
    for i, source in enumerate(inputs.split(1)):
        rng.shuffle(order)
        for key in order:
            case = cases[key]
            torch.cuda.synchronize()
            start = time.perf_counter()
            if case is None:
                pixels = native.decode(source[:, :, None])
            else:
                codec, calls, scale = case
                base = align(source, stats)
                initial = torch.zeros_like(base)
                if scale:
                    initial[:, :32] = torch.randn_like(base[:, :32]) * scale
                zero = torch.zeros(1, device="cuda")
                residual = sample(
                    model, source, base, initial, zero, zero.bool(), zero + 1, calls=calls
                )
                raw = (base + stats["std"] * residual) * stats["scale"] + stats["center"]
                pixels = codec.decode_raw(raw[:, :, None])
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            assert pixels.shape == (1, 4, 1024, 1024) and pixels.isfinite().all()
            if i >= 8:
                times[key].append(elapsed)
    for key in cases:
        print(key, *np.percentile(times[key], [50, 95]))
    write_json(ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_qwen_v1_speed" / "isolated.json", dict(times))


if __name__ == "__main__":
    main()
