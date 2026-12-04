"""
Benchmark of autoresearch 8 (MiniMax-H3 video latent upscaler, 256x256x22 -> 512x512x39) for one run file or a
non-learned / third-party reference.

Sets (built by `scripts/data/encode_h3_video_datasets.py`):
    data/benchmarks/vk50k_1k_h3_video            1000 vk-50k clips: input full_256_22 [24, 7, 16, 16], target
                                                 full_512_39 [24, 12, 32, 32], ground truth pixels [39, 512, 512, 3]
    data/benchmarks/vk50k_200_h3_video_offsize   first 200 of them, 208x144 -> 416x288 (latents 13x9 -> 26x18, not
                                                 divisible by 8 or 16 token windows)

Every prediction is decoded with the full H3 video VAE (bf16 decoder, released tiling) and compared with the ground
truth pixels. Metrics (`quality` in metrics.json):
    fid, patch_fid       Inception FID on all 39 frames (whole frames resized to 299 / native 256 px tiles)
    fvd                  StyleGAN-V I3D (Kinetics-400 logits, 400-d), whole 39-frame clips resized to 224
    psnr                 mean per-clip PSNR at 512 (all frames)
    low_res_mse, chroma_ciede2000   prediction vs ground truth both reduced to the input grid (frames 0, 2, ..., 38;
                         bilinear 2x downsampling); low_res_mse is reported x1e4
    temporal_mse         MSE of frame differences (prediction vs ground truth), x1e4
    latent_mse           vs the encoded ground truth full_512_39 (runs and latent references only)
    motion_*             psnr / temporal_mse / fvd on the 200 clips with the largest ground truth frame differences
    offsize_*            psnr, latent_mse and border excess (mean absolute error in the outer 32 px bands minus the
                         interior, bottom / right and top / left) on the off-size set
`efficiency`: latency_ms_p95 / mean of one compiled `single_forward` at batch 1 (7x16x16 -> 12x32x32),
end_to_end_latency_ms_p95 (compiled `upscale`, all sampling steps, no decode), peak_vram_mb (eager `upscale` at batch 1,
weights included).

Results: runs -> outputs/research/ar08_h3_video/<run>/benchmark/ (metrics.json, videos/<clip>.mp4 for the first 10
clips); references -> outputs/benchmarks/vk50k_1k_h3_video/reference_<name>/.

Run:
    python research/ar08_h3_video/benchmark.py --prepare-cache            # ground truth statistics + videos, once
    python research/ar08_h3_video/benchmark.py --run research/ar08_h3_video/runs/run_0000.py [--smoke]
    python research/ar08_h3_video/benchmark.py --reference oracle|oracle_tiny_latents|bilinear_39|trilinear_22|lbh_39
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from torchmetrics.image.fid import FrechetInceptionDistance

from stdev.benchmark.fid import split_into_patches
from stdev.benchmark.metrics import ciede2000, downsample_by_two, rgb_to_lab
from stdev.benchmark.profiling import measure_latency, measure_model_memory
from stdev.benchmark.run_files import load_run, phase_of
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    MODELS_DIRECTORY,
    research_run_directory,
)
from stdev.vaes.minimax_h3_vae import MiniMaxH3VAE

SET_NAME = "vk50k_1k_h3_video"
OFFSIZE_SET_NAME = "vk50k_200_h3_video_offsize"
INPUT_KEY = "full_256_22"
TARGET_KEY = "full_512_39"
OFFSIZE_INPUT_KEY = "full_208x144_22"
OFFSIZE_TARGET_KEY = "full_416x288_39"
OUTPUT_FRAMES = 12
PIXEL_FRAMES = 39
REFERENCES = ("oracle", "oracle_tiny_latents", "bilinear_39", "trilinear_22", "lbh_39")
OFFSIZE_REFERENCES = ("oracle", "trilinear_22")
FULL_VAE_PATH = MODELS_DIRECTORY / "MiniMax-H3" / "vae"
I3D_PATH = MODELS_DIRECTORY / "i3d_torchscript.pt"
I3D_SIZE = 224
PATCH_SIZE = 256
BORDER_PIXELS = 32
NUM_MOTION_CLIPS = 200
NUM_SAVED_VIDEOS = 10
VIDEO_FPS = 24
UPSCALE_BATCH_SIZE = 4
DECODE_BATCH_SIZE = 2
WARMUP_ITERATIONS = 10
LATENCY_ITERATIONS = 100
END_TO_END_ITERATIONS = 10
MEMORY_ITERATIONS = 2
SMOKE_NUM_CLIPS = 8
SMOKE_NUM_OFFSIZE = 4
SMOKE_ITERATIONS = 2


class ClipSet(Dataset):
    """
    Clips of a benchmark set in manifest order: latents (all keys) and ground truth pixels.
    """

    def __init__(self, set_name: str, max_clips: int | None) -> None:
        self.directory = BENCHMARK_DATA_DIRECTORY / set_name
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.names = [clip["name"] for clip in manifest["clips"]][:max_clips]

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """
        returns:
            index, latents of every key ([24, T, h, w] float32), pixels: [3, 39, H, W] uint8 RGB
        """
        name = self.names[index]
        sample = {key: value.float() for key, value in load_file(str(self.directory / "latents" / f"{name}.safetensors")).items()}
        pixels = np.load(self.directory / "pixels" / f"{name}.npy")
        sample["pixels"] = torch.from_numpy(pixels).permute(3, 0, 1, 2)
        sample["index"] = torch.tensor(index)
        return sample


def clip_loader(clip_set: ClipSet, batch_size: int) -> DataLoader:
    return DataLoader(clip_set, batch_size=batch_size, num_workers=4, prefetch_factor=2, pin_memory=True)


def frames_of(video: torch.Tensor) -> torch.Tensor:
    """
    args:
        video: [B, 3, T, H, W]
    returns:
        frames: [B * T, 3, H, W]
    """
    return video.permute(0, 2, 1, 3, 4).flatten(0, 1)


class I3DFeatures:
    """
    FVD features of the StyleGAN-V I3D TorchScript: clips resized to 224, values in [-1, 1], 400-d logits.
    """

    def __init__(self) -> None:
        self.model = torch.jit.load(str(I3D_PATH)).eval().cuda()

    @torch.no_grad()
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        """
        args:
            video: [B, 3, T, H, W], pixel_values: [0...1]
        returns:
            features: [B, 400], dtype: torch.float64
        """
        batch_size, _, frames, _, _ = video.shape
        resized = functional.interpolate(frames_of(video), size=(I3D_SIZE, I3D_SIZE), mode="bilinear", antialias=True)
        resized = resized.reshape(batch_size, frames, 3, I3D_SIZE, I3D_SIZE).permute(0, 2, 1, 3, 4)
        features = self.model(resized * 2 - 1, rescale=False, resize=False, return_features=True)
        return features.double()


def frechet_distance(features_first: torch.Tensor, features_second: torch.Tensor) -> float:
    """
    args:
        features_first: [N, D], features_second: [M, D], dtype: torch.float64
    returns:
        Frechet distance of the Gaussian fits
    """
    if features_first.shape[0] < 2 or features_second.shape[0] < 2:
        return float("nan")
    mean_first, mean_second = features_first.mean(0), features_second.mean(0)
    covariance_first, covariance_second = torch.cov(features_first.T), torch.cov(features_second.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance_first)
    root_first = eigenvectors @ torch.diag(eigenvalues.clamp(min=0).sqrt()) @ eigenvectors.T
    trace_sqrt = torch.linalg.eigvalsh(root_first @ covariance_second @ root_first).clamp(min=0).sqrt().sum()
    distance = (mean_first - mean_second).square().sum() + covariance_first.trace() + covariance_second.trace() - 2 * trace_sqrt
    return float(distance)


def new_fid_metric() -> FrechetInceptionDistance:
    return FrechetInceptionDistance(feature=2048, reset_real_features=False).cuda()


REAL_STATE_NAMES = ("real_features_sum", "real_features_cov_sum", "real_features_num_samples")
FID_CHUNK = 64


def update_fid(metric: FrechetInceptionDistance, images: torch.Tensor, real: bool) -> None:
    """
    args:
        images: [N, 3, H, W], dtype: uint8, fed to Inception in chunks of FID_CHUNK
    """
    for start in range(0, images.shape[0], FID_CHUNK):
        metric.update(images[start : start + FID_CHUNK], real=real)


def to_uint8(frames: torch.Tensor) -> torch.Tensor:
    return frames.clamp(0, 1).mul(255).round().to(torch.uint8)


def save_video(video: torch.Tensor, path: Path) -> None:
    """
    args:
        video: [3, T, H, W], pixel_values: [0...1]
    """
    frames = to_uint8(video).permute(1, 2, 3, 0).cpu().numpy()  # [T, H, W, 3]
    height, width = frames.shape[1:3]
    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(VIDEO_FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "15", str(path),
    ]
    subprocess.run(command, input=frames.tobytes(), check=True)


def cache_directory(smoke: bool, temporary: Path) -> Path:
    return temporary / "cache" if smoke else BENCHMARK_CACHE_DIRECTORY / SET_NAME


@torch.no_grad()
def prepare_cache(clip_set: ClipSet, directory: Path, i3d: I3DFeatures, videos_directory: Path | None) -> None:
    """
    Ground truth FID statistics (frames, patches), I3D features and motion scores of the main set.
    """
    directory.mkdir(parents=True, exist_ok=True)
    fid, patch_fid = new_fid_metric(), new_fid_metric()
    features, motion = [], []
    for batch in clip_loader(clip_set, DECODE_BATCH_SIZE):
        video = batch["pixels"].cuda().float() / 255  # [B, 3, T, H, W]
        frames = to_uint8(frames_of(video))
        update_fid(fid, frames, real=True)
        update_fid(patch_fid, split_into_patches(frames, PATCH_SIZE), real=True)
        features.append(i3d(video).cpu())
        motion.append((video[:, :, 1:] - video[:, :, :-1]).abs().mean(dim=(1, 2, 3, 4)).cpu())
        if videos_directory is not None:
            for position, index in enumerate(batch["index"].tolist()):
                if index < NUM_SAVED_VIDEOS:
                    save_video(video[position], videos_directory / f"{clip_set.names[index]}.mp4")
    for name, metric in (("fid", fid), ("patch_fid", patch_fid)):
        torch.save({state: getattr(metric, state).cpu() for state in REAL_STATE_NAMES}, directory / f"{name}_real.pt")
    torch.save({"i3d": torch.cat(features), "motion": torch.cat(motion)}, directory / "video_statistics.pt")


def load_fid_metric(path: Path) -> FrechetInceptionDistance:
    metric = new_fid_metric()
    state = torch.load(path, map_location="cuda")
    for name in REAL_STATE_NAMES:
        setattr(metric, name, state[name])
    return metric


def border_excess(error: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    args:
        error: [B, 3, T, H, W], absolute pixel error
    returns:
        bottom_right, top_left: [B], band MAE minus interior MAE, pixel_values: [0...255]
    """
    band = BORDER_PIXELS
    interior = error[..., band:-band, band:-band].mean(dim=(1, 2, 3, 4))
    bottom_right = (error[..., -band:, :].mean(dim=(1, 2, 3, 4)) + error[..., :, -band:].mean(dim=(1, 2, 3, 4))) / 2
    top_left = (error[..., :band, :].mean(dim=(1, 2, 3, 4)) + error[..., :, :band].mean(dim=(1, 2, 3, 4))) / 2
    return 255 * (bottom_right - interior), 255 * (top_left - interior)


def psnr_per_clip(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (prediction - target).square().mean(dim=(1, 2, 3, 4))
    return -10 * torch.log10(mse.clamp(min=1e-10))


Predictor = Callable[[dict[str, torch.Tensor], bool], tuple[torch.Tensor, torch.Tensor | None]]


def build_reference_predictor(reference: str, vae: MiniMaxH3VAE) -> Predictor:
    """
    returns:
        predict(batch, offsize) -> (pixels [B, 3, 39, H, W] in [0...1] float32, latents [B, 24, 12, h, w] or None)
    """
    lbh = None
    if reference == "lbh_39":
        from stdev.benchmark.lbh_h3_upscaler import LbhH3Upscaler

        lbh = LbhH3Upscaler()

    def predict(batch: dict[str, torch.Tensor], offsize: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        if reference == "oracle":
            latents = batch[OFFSIZE_TARGET_KEY if offsize else TARGET_KEY].cuda()
            return decode(vae, latents), latents
        if reference == "oracle_tiny_latents":
            latents = batch["tiny_512_39"].cuda()
            return decode(vae, latents), latents
        if reference == "lbh_39":
            latents = lbh.upscale(batch["full_256_39"].cuda())
            return decode(vae, latents), latents
        if reference == "bilinear_39":
            low = decode(vae, batch["full_256_39"].cuda())  # [B, 3, 39, h, w]
            batch_size, _, frames, height, width = low.shape
            upscaled = functional.interpolate(frames_of(low), scale_factor=2, mode="bilinear", align_corners=False)
            return upscaled.reshape(batch_size, frames, 3, 2 * height, 2 * width).permute(0, 2, 1, 3, 4), None
        if reference == "trilinear_22":
            low = decode(vae, batch[OFFSIZE_INPUT_KEY if offsize else INPUT_KEY].cuda())  # [B, 3, 22, h, w]
            return trilinear_2x(low), None
        raise ValueError(reference)

    return predict


def trilinear_2x(low: torch.Tensor) -> torch.Tensor:
    """
    Output frame k at input time k / 2 (linear between input frames), bilinear 2x in space.

    args:
        low: [B, 3, 22, h, w]
    returns:
        video: [B, 3, 39, 2h, 2w]
    """
    batch_size, _, _, height, width = low.shape
    times = torch.arange(PIXEL_FRAMES, device=low.device) / 2
    first = times.floor().long()
    second = times.ceil().long()
    weight = (times - first)[None, None, :, None, None]
    temporal = low[:, :, first] * (1 - weight) + low[:, :, second] * weight
    upscaled = functional.interpolate(frames_of(temporal), scale_factor=2, mode="bilinear", align_corners=False)
    return upscaled.reshape(batch_size, PIXEL_FRAMES, 3, 2 * height, 2 * width).permute(0, 2, 1, 3, 4)


def build_run_predictor(run: object, vae: MiniMaxH3VAE) -> Predictor:
    def predict(batch: dict[str, torch.Tensor], offsize: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        latents = batch[OFFSIZE_INPUT_KEY if offsize else INPUT_KEY].cuda()
        chunks = [
            run.upscale(latents[start : start + UPSCALE_BATCH_SIZE], OUTPUT_FRAMES).float()
            for start in range(0, latents.shape[0], UPSCALE_BATCH_SIZE)
        ]
        upscaled = torch.cat(chunks)
        expected = (latents.shape[0], 24, OUTPUT_FRAMES, 2 * latents.shape[-2], 2 * latents.shape[-1])
        if tuple(upscaled.shape) != expected:
            raise ValueError(f"upscale returned {tuple(upscaled.shape)}, expected {expected}")
        return decode(vae, upscaled), upscaled

    return predict


@torch.no_grad()
def decode(vae: MiniMaxH3VAE, latents: torch.Tensor) -> torch.Tensor:
    """
    returns:
        pixels: [B, 3, T, H, W], pixel_values: [0...1] (clamped), dtype: torch.float32
    """
    chunks = [vae.decode(latents[start : start + DECODE_BATCH_SIZE]).float() for start in range(0, latents.shape[0], DECODE_BATCH_SIZE)]
    return torch.cat(chunks).clamp(0, 1)


@torch.no_grad()
def evaluate_main(
    predict: Predictor, clip_set: ClipSet, cache: Path, i3d: I3DFeatures, videos_directory: Path
) -> dict[str, float]:
    fid = load_fid_metric(cache / "fid_real.pt")
    patch_fid = load_fid_metric(cache / "patch_fid_real.pt")
    statistics = torch.load(cache / "video_statistics.pt")
    count = len(clip_set)
    real_features = statistics["i3d"][:count]
    motion_order = torch.argsort(statistics["motion"][:count], descending=True)
    motion_set = set(motion_order[: min(NUM_MOTION_CLIPS, max(1, count // 5))].tolist())
    per_clip: dict[str, list[float]] = {name: [] for name in ("psnr", "low_res_mse", "chroma", "temporal_mse", "latent_mse")}
    indices, features = [], []
    for batch in clip_loader(clip_set, UPSCALE_BATCH_SIZE):
        prediction, latents = predict(batch, False)
        target = batch["pixels"].cuda().float() / 255
        if latents is not None:
            per_clip["latent_mse"] += (latents - batch[TARGET_KEY].cuda()).square().mean(dim=(1, 2, 3, 4)).tolist()
        per_clip["psnr"] += psnr_per_clip(prediction, target).tolist()
        low_prediction = downsample_by_two(frames_of(prediction[:, :, 0::2])).double()
        low_target = downsample_by_two(frames_of(target[:, :, 0::2])).double()
        batch_size = prediction.shape[0]
        per_clip["low_res_mse"] += (low_prediction - low_target).square().reshape(batch_size, -1).mean(1).mul(1e4).tolist()
        color = ciede2000(rgb_to_lab(low_prediction), rgb_to_lab(low_target))
        per_clip["chroma"] += color.reshape(batch_size, -1).mean(1).tolist()
        temporal_error = (prediction.diff(dim=2) - target.diff(dim=2)).square().mean(dim=(1, 2, 3, 4))
        per_clip["temporal_mse"] += temporal_error.mul(1e4).tolist()
        frames = to_uint8(frames_of(prediction))
        update_fid(fid, frames, real=False)
        update_fid(patch_fid, split_into_patches(frames, PATCH_SIZE), real=False)
        features.append(i3d(prediction).cpu())
        indices += batch["index"].tolist()
        for position, index in enumerate(batch["index"].tolist()):
            if index < NUM_SAVED_VIDEOS:
                save_video(prediction[position], videos_directory / f"{clip_set.names[index]}.mp4")
    features = torch.cat(features)
    is_motion = torch.tensor([index in motion_set for index in indices])
    motion_indices = sorted(motion_set)
    quality = {
        "fid": float(fid.compute()),
        "patch_fid": float(patch_fid.compute()),
        "fvd": frechet_distance(features, real_features),
        "psnr": float(np.mean(per_clip["psnr"])),
        "low_res_mse": float(np.mean(per_clip["low_res_mse"])),
        "chroma_ciede2000": float(np.mean(per_clip["chroma"])),
        "temporal_mse": float(np.mean(per_clip["temporal_mse"])),
        "motion_psnr": float(np.mean(np.array(per_clip["psnr"])[is_motion.numpy()])),
        "motion_temporal_mse": float(np.mean(np.array(per_clip["temporal_mse"])[is_motion.numpy()])),
        "motion_fvd": frechet_distance(features[is_motion], real_features[motion_indices]),
    }
    if per_clip["latent_mse"]:
        quality["latent_mse"] = float(np.mean(per_clip["latent_mse"]))
    return quality


@torch.no_grad()
def evaluate_offsize(predict: Predictor, clip_set: ClipSet) -> dict[str, float]:
    per_clip: dict[str, list[float]] = {name: [] for name in ("psnr", "latent_mse", "bottom_right", "top_left")}
    for batch in clip_loader(clip_set, UPSCALE_BATCH_SIZE):
        prediction, latents = predict(batch, True)
        target = batch["pixels"].cuda().float() / 255
        if latents is not None:
            per_clip["latent_mse"] += (latents - batch[OFFSIZE_TARGET_KEY].cuda()).square().mean(dim=(1, 2, 3, 4)).tolist()
        per_clip["psnr"] += psnr_per_clip(prediction, target).tolist()
        bottom_right, top_left = border_excess((prediction - target).abs())
        per_clip["bottom_right"] += bottom_right.tolist()
        per_clip["top_left"] += top_left.tolist()
    quality = {
        "offsize_psnr": float(np.mean(per_clip["psnr"])),
        "offsize_border_excess_bottom_right": float(np.mean(per_clip["bottom_right"])),
        "offsize_border_excess_top_left": float(np.mean(per_clip["top_left"])),
    }
    if per_clip["latent_mse"]:
        quality["offsize_latent_mse"] = float(np.mean(per_clip["latent_mse"]))
    return quality


def measure_run_efficiency(run: object, smoke: bool) -> dict[str, float]:
    latents = torch.randn(1, 24, 7, 16, 16, device="cuda")
    iterations = SMOKE_ITERATIONS if smoke else MEMORY_ITERATIONS
    efficiency = measure_model_memory(run.prepare_to_benchmark, lambda: run.upscale(latents, OUTPUT_FRAMES), iterations)
    if not smoke:
        compile_start = time.perf_counter()
        run.compile()
        run.single_forward(latents, OUTPUT_FRAMES)
        efficiency["compile_seconds"] = time.perf_counter() - compile_start
    single = measure_latency(
        lambda: run.single_forward(latents, OUTPUT_FRAMES),
        0 if smoke else WARMUP_ITERATIONS,
        SMOKE_ITERATIONS if smoke else LATENCY_ITERATIONS,
    )
    efficiency["latency_ms_p95"] = single["p95"]
    efficiency["latency_ms_mean"] = single["mean"]
    end_to_end = measure_latency(
        lambda: run.upscale(latents, OUTPUT_FRAMES), 0 if smoke else 2, SMOKE_ITERATIONS if smoke else END_TO_END_ITERATIONS
    )
    efficiency["end_to_end_latency_ms_p95"] = end_to_end["p95"]
    return efficiency


def measure_lbh_efficiency(smoke: bool) -> dict[str, float]:
    from stdev.benchmark.lbh_h3_upscaler import LbhH3Upscaler

    latents = torch.randn(1, 24, 12, 16, 16, device="cuda")
    holder: dict[str, LbhH3Upscaler] = {}
    efficiency = measure_model_memory(lambda: holder.setdefault("model", LbhH3Upscaler()), lambda: holder["model"].upscale(latents), 2)
    single = measure_latency(lambda: holder["model"].upscale(latents), 0 if smoke else WARMUP_ITERATIONS, SMOKE_ITERATIONS if smoke else LATENCY_ITERATIONS)
    efficiency["latency_ms_p95"] = single["p95"]
    efficiency["latency_ms_mean"] = single["mean"]
    efficiency["note"] = "eager fp16 forward on 12x16x16 (spatial only, one pass)"
    del holder
    torch.cuda.empty_cache()
    return efficiency


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, help="research run file")
    group.add_argument("--reference", choices=REFERENCES)
    group.add_argument("--prepare-cache", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="8 clips, temporary cache, nothing is written")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    smoke = arguments.smoke
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    clip_set = ClipSet(SET_NAME, SMOKE_NUM_CLIPS if smoke else None)
    offsize_set = ClipSet(OFFSIZE_SET_NAME, SMOKE_NUM_OFFSIZE if smoke else None)
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        cache = cache_directory(smoke, temporary)
        i3d = I3DFeatures()
        if arguments.prepare_cache or smoke or not (cache / "video_statistics.pt").exists():
            videos = None if smoke else BENCHMARK_OUTPUTS_DIRECTORY / SET_NAME / "ground_truth" / "videos"
            if videos is not None:
                videos.mkdir(parents=True, exist_ok=True)
            prepare_cache(clip_set, cache, i3d, videos)
            if arguments.prepare_cache:
                return

        start_time = time.perf_counter()
        efficiency: dict[str, float] = {}
        if arguments.run is not None:
            run = load_run(arguments.run)
            name = run.get_name()
            results_directory = research_run_directory(phase_of(arguments.run), name) / "benchmark"
            efficiency = measure_run_efficiency(run, smoke)
            if not smoke:
                torch._dynamo.reset()
            run.prepare_to_benchmark()
        else:
            name = f"reference_{arguments.reference}"
            results_directory = BENCHMARK_OUTPUTS_DIRECTORY / SET_NAME / name
            if arguments.reference == "lbh_39":
                efficiency = measure_lbh_efficiency(smoke)
        if smoke:
            results_directory = temporary / "results"
        if results_directory.exists():
            shutil.rmtree(results_directory)
        videos_directory = results_directory / "videos"
        videos_directory.mkdir(parents=True)

        vae = MiniMaxH3VAE(str(FULL_VAE_PATH), device="cuda", dtype=torch.bfloat16)
        if arguments.run is not None:
            predict = build_run_predictor(run, vae)
        else:
            predict = build_reference_predictor(arguments.reference, vae)
        quality = evaluate_main(predict, clip_set, cache, i3d, videos_directory)
        if arguments.run is not None or arguments.reference in OFFSIZE_REFERENCES:
            quality.update(evaluate_offsize(predict, offsize_set))
        metrics = {
            "settings": {
                "name": name,
                "set": SET_NAME,
                "offsize_set": OFFSIZE_SET_NAME,
                "decoder": "MiniMax-H3 video VAE, bf16, released tiling",
                "smoke": smoke,
                "num_clips": len(clip_set),
                "num_offsize_clips": len(offsize_set),
                "quality_seconds": time.perf_counter() - start_time,
            },
            "quality": quality,
            "efficiency": efficiency,
        }
        if not smoke:
            (results_directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
