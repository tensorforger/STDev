"""Evaluate AR11's four-call sampler on the opaque subset of the RGBA task."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    EXPORTS_DIRECTORY,
    MODELS_DIRECTORY,
)
from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.sampling import sample
from stdev.pipelines.ayvae.scaling import DATA, ROOT, config
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae"


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    parser.add_argument("--smoke", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    root = args.smoke or ROOT / str(args.index)
    stats = load_file(
        DEV_DIRECTORY / "test.safetensors" if args.smoke else DATA / "stats.safetensors",
        device="cuda",
    )
    model = AyUpscaler(config(args.index))
    state = (
        torch.load(root / "state.pt", map_location="cpu", weights_only=True, mmap=True)["model"]
        if args.smoke
        else load_file(root / "raw_3600.safetensors")
    )
    model.load_state_dict(state)
    model.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last).eval()
    codec = SteppeRGBAVAE(
        EXPORTS_DIRECTORY / "steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors"
    ).model
    pixels = torch.ones(1, 1, 512, 512, device="cuda")
    alpha = codec.alpha.encode(pixels)[:, :, 0]
    low = torch.from_numpy(np.load(AXIS / "low_rgb.npy", mmap_mode="c"))
    data = ImageBenchmarkSet(AXIS, (), 1000)

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """CPU indices [B] to teacher decoded [B,3,1024,1024] RGB in [0,1], unclipped."""
        source = torch.cat([low[indices].cuda(), alpha.expand(len(indices), -1, -1, -1)], 1)
        raw = sample(model, source, stats)
        return torch.cat([codec.rgb.decode(part[:, :32, None]) for part in raw.split(4)])

    if args.smoke:
        prediction = predict(torch.arange(8))
        assert prediction.shape == (8, 3, 1024, 1024) and prediction.isfinite().all()
        print("smoke", prediction.mean().item())
        return
    evaluator = build_fid_evaluator(data, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)
    results = evaluate_quality(predict, data, evaluator, 1024, None, 0)
    print(results, flush=True)
    (root / "axis.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
