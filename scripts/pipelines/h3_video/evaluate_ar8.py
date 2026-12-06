"""Evaluate one production snapshot on the single-resolution, joint AR8 benchmark."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from stdev.paths import BENCHMARK_CACHE_DIRECTORY, BENCHMARK_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.h3_video.model import H3VideoUpscalerTransformer, pad_source
from stdev.pipelines.h3_video.pretrain.benchmark import load_snapshot_model, sample_snapshot
from stdev.pipelines.h3_video.pretrain.config import BENCHMARK_SAMPLER
from stdev.vaes.minimax_h3_vae import MiniMaxH3VAE

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar08_h3_video"))
import benchmark as ar8  # noqa: E402


class SnapshotRun:
    """Adapter for AR8's batch sampler and single-forward efficiency measurement."""

    def __init__(self, snapshot: Path, weights: str, steps: int | None = None) -> None:
        self.snapshot = snapshot
        self.weights = weights
        self.steps = steps
        self.model: H3VideoUpscalerTransformer

    def prepare_to_benchmark(self) -> None:
        self.model = load_snapshot_model(self.snapshot, self.weights, torch.device("cuda"))

    def compile(self) -> None:
        self.model.compile_blocks(dynamic=False)

    def upscale(self, latents: torch.Tensor, output_frames: int) -> torch.Tensor:
        """Map normalized [B,24,7,16,16] H3 latents to [B,24,12,32,32] with null HFF."""
        return sample_snapshot(self.model, latents, output_frames, steps=self.steps)

    @torch.no_grad()
    def single_forward(self, latents: torch.Tensor, output_frames: int) -> torch.Tensor:
        """Return one velocity prediction [B,24,12,32,32] for normalized [B,24,7,16,16] latents."""
        source = pad_source(latents)
        batch, channels, _, height, width = source.shape
        noise = torch.randn(
            batch,
            channels,
            output_frames,
            2 * height,
            2 * width,
            device=source.device,
            dtype=torch.bfloat16,
        )
        sigma = torch.ones(batch, device=source.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(
                noise,
                sigma,
                source.bfloat16(),
                torch.zeros_like(sigma),
                torch.zeros_like(sigma, dtype=torch.bool),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-cache", action="store_true")
    action.add_argument("--snapshot", type=Path)
    parser.add_argument("--weights", choices=("raw", "ema"), default="raw")
    parser.add_argument("--steps", type=int, choices=(1, 2, 3, 4), help="Uniform Euler steps for a multistep student.")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    clips = ar8.ClipSet(ar8.SET_NAME, None)
    manifest = json.loads((clips.directory / "manifest.json").read_text())
    signature = hashlib.sha256(json.dumps(manifest["clips"], sort_keys=True).encode()).hexdigest()
    if len(set(clips.names)) != 1000 or len(clips) != 1000 or manifest["missing"]:
        raise ValueError("The full AR8 benchmark requires all 1,000 distinct held-out clips")
    cache = BENCHMARK_CACHE_DIRECTORY / ar8.SET_NAME
    cache_signature = cache / "manifest.sha256"
    i3d = ar8.I3DFeatures()
    if args.prepare_cache:
        videos = BENCHMARK_OUTPUTS_DIRECTORY / ar8.SET_NAME / "ground_truth" / "videos"
        videos.mkdir(parents=True, exist_ok=True)
        ar8.prepare_cache(clips, cache, i3d, videos)
        cache_signature.write_text(signature)
        return
    if not cache_signature.is_file() or cache_signature.read_text() != signature:
        raise ValueError("Build the matching real-feature cache with --prepare-cache first")
    snapshot = args.snapshot.resolve(strict=True)
    metadata = json.loads(snapshot.with_suffix(".json").read_text())
    output = snapshot.parent.parent / "evaluations" / snapshot.stem / ar8.SET_NAME / args.weights
    architecture = metadata.get("architecture")
    sampler = vars(BENCHMARK_SAMPLER)
    steps = args.steps
    if architecture == "H3VideoMultistepStudentTransformer":
        steps = steps or 1
        output = output / f"steps_{steps}"
        sampler = {"steps": steps, "shift": 1.0, "noise_scale": 1.0, "guidance": 1.0}
    elif steps is not None:
        parser.error("--steps requires a multistep student snapshot")
    elif architecture == "H3VideoStudentTransformer":
        sampler = {"steps": 1, "noise_scale": 1.0, "guidance": 1.0}
    videos = output / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    run = SnapshotRun(snapshot, args.weights, steps)
    print("Measuring AR8 batch-one efficiency", flush=True)
    efficiency = ar8.measure_run_efficiency(run, False)
    torch._dynamo.reset()
    run.prepare_to_benchmark()
    torch.cuda.empty_cache()
    vae = MiniMaxH3VAE(str(ar8.FULL_VAE_PATH), device="cuda", dtype=torch.bfloat16)
    del vae.model.encoder
    print("Scoring 1,000 clips in AR8 manifest order", flush=True)
    start = time.perf_counter()
    predict = ar8.build_run_predictor(run, vae)

    def predict_batch(batch: dict[str, torch.Tensor], offsize: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Decode [B,24,7,16,16] inputs to [B,3,39,512,512] RGB in [0,1] and return the predicted latents."""
        processed = batch["index"][0].item()
        if processed and processed % 100 == 0:
            print(f"{processed}/{len(clips)} clips scored", flush=True)
        return predict(batch, offsize)

    quality = ar8.evaluate_main(predict_batch, clips, cache, i3d, videos)
    results = {
        "settings": {
            "snapshot": snapshot.name,
            "weights": args.weights,
            "step": metadata["step"],
            "set": ar8.SET_NAME,
            "manifest_sha256": signature,
            "num_clips": len(clips),
            "num_motion_clips": ar8.NUM_MOTION_CLIPS,
            "mode": "spatiotemporal",
            "input": "22x256x256 at 12 fps",
            "output": "39x512x512 at 24 fps",
            "decoder": "MiniMax-H3 video VAE, bf16, released tiling",
            "sampler": sampler,
            "seed_per_batch": 0,
            "sampling_batch_size": ar8.UPSCALE_BATCH_SIZE,
            "hff": None,
            "device": torch.cuda.get_device_name(),
            "quality_seconds": time.perf_counter() - start,
        },
        "quality": quality,
        "efficiency": efficiency,
    }
    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False))
    temporary.replace(output / "metrics.json")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
