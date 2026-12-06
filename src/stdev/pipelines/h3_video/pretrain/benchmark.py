"""
Visual benchmark of the H3 video upscaler pretraining: 10 held-out vk-50k clips (the AR8 benchmark selection, never
trained on) at mixed target shapes, lengths and upscale modes (VISUAL_BENCHMARK_SHAPES: 6 spatiotemporal, 2 spatial,
2 temporal), full VAE encodes (released encode, fp32 encoder) of the target and of the input of the mode (12 fps half
size / 24 fps half size / 12 fps full size). Every snapshot (raw and EMA, null hff, BENCHMARK_SAMPLER) is
decoded with the full VAE and compared with the ground truth pixels; with 10 clips the numbers are noisy and only show
the dynamics. Per clip an mp4 [trilinear | prediction | ground truth] is saved.

Metrics (means over clips): psnr, low_res_mse (x1e4, prediction and ground truth bilinear 2x down at the input frame
times 0, 2, ...), de00 (CIEDE2000 on the same grid), temporal_mse (x1e4, mean squared error of frame differences),
latent_mse (vs the target latents); also per mode (`by_mode` in metrics.json, tensorboard). The trilinear reference
(decoded input, linear in time for the 12 fps modes, bilinear 2x for the half size modes) is measured once at build
time.

Usage:
    python -m stdev.pipelines.h3_video.pretrain.benchmark --build --data-run-name DATA
    python -m stdev.pipelines.h3_video.pretrain.benchmark --watch --run-name RUN --data-run-name DATA [--gpu 5]
    python -m stdev.pipelines.h3_video.pretrain.benchmark --snapshot PATH --data-run-name DATA [--weights raw ema]
"""

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file
from torch.utils.tensorboard import SummaryWriter

from stdev.benchmark.metrics import ciede2000, rgb_to_lab
from stdev.pipelines.h3_video.distill.student import (
    H3VideoMultistepStudentTransformer,
    H3VideoStudentTransformer,
    multistep_upscale,
    single_step,
)
from stdev.pipelines.h3_video.model import (
    UPSCALE_MODES,
    H3VideoUpscalerTransformer,
    ModelConfig,
    upscale,
)
from stdev.pipelines.h3_video.pretrain.clips import (
    build_s3_client,
    download_clip,
    list_clip_keys,
    resize_frames,
)
from stdev.pipelines.h3_video.pretrain.config import (
    BENCHMARK_SAMPLER,
    H3_VAE_DIRECTORY,
    LENGTH_MODES,
    RESIDUAL_MEAN,
    RESIDUAL_STD,
    VISUAL_BENCHMARK_SEED,
    VISUAL_BENCHMARK_SHAPES,
)
from stdev.training.run_paths import RunPaths, data_run_paths, training_run_paths
from stdev.vaes.minimax_h3_vae import MiniMaxH3VAE

VIDEO_FPS = 24
WATCH_INTERVAL_SECONDS = 30.0
METRIC_NAMES = ("psnr", "low_res_mse", "de00", "temporal_mse", "latent_mse")


def build_benchmark_set(directory: Path, device: torch.device) -> None:
    """
    clip_<index>.safetensors: latents_source [24, T_s, h, w], latents_target [24, T_t, 2h, 2w], ground_truth uint8
    [T_t, H, W, 3], trilinear uint8 [T_t, H, W, 3]; manifest.json with the clip keys, shapes and the trilinear metrics.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _, held_out_keys = list_clip_keys()
    generator = random.Random(VISUAL_BENCHMARK_SEED)
    keys = generator.sample(held_out_keys, len(VISUAL_BENCHMARK_SHAPES))
    client = build_s3_client()
    vae = MiniMaxH3VAE(str(H3_VAE_DIRECTORY), device=device, dtype=torch.float32)
    manifest = {"clips": []}
    for index, (key, (length_mode, height, width, upscale_mode)) in enumerate(zip(keys, VISUAL_BENCHMARK_SHAPES)):
        frames = download_clip(client, key)
        target_frames, source_frames = LENGTH_MODES[length_mode]
        is_spatial, is_temporal = upscale_mode != "temporal", upscale_mode != "spatial"
        start = generator.randint(0, frames.shape[0] - 2 * source_frames + 1)
        aspect = width / height
        crop_height = round(min(frames.shape[1], frames.shape[2] / aspect))
        crop_width = round(crop_height * aspect)
        top = (frames.shape[1] - crop_height) // 2
        left = (frames.shape[2] - crop_width) // 2
        crop = frames[start:, top : top + crop_height, left : left + crop_width]
        target = resize_frames(crop[:target_frames], width, height)
        source_scale = 2 if is_spatial else 1
        source_frames_pixels = crop[0 : 2 * source_frames : 2] if is_temporal else crop[:target_frames]
        source = resize_frames(source_frames_pixels, width // source_scale, height // source_scale)
        with torch.no_grad():
            latents_target = vae.encode(to_video(torch.from_numpy(target), device))[0]
            latents_source = vae.encode(to_video(torch.from_numpy(source), device))[0]
            decoded_source = to_video(torch.from_numpy(decoded_uint8(vae, latents_source)), device)
            trilinear = trilinear_2x(decoded_source, target_frames, is_spatial, is_temporal)
        tensors = {
            "latents_source": latents_source.cpu(),
            "latents_target": latents_target.cpu(),
            "ground_truth": torch.from_numpy(target),
            "trilinear": to_uint8_frames(trilinear),
        }
        save_file(tensors, str(directory / f"clip_{index:02d}.safetensors"))
        metrics = clip_metrics(tensors["trilinear"], tensors["ground_truth"], None, None, device)
        manifest["clips"].append(
            {"index": index, "key": key, "start": start, "length_mode": length_mode, "height": height, "width": width}
            | {"upscale_mode": upscale_mode, "trilinear": metrics}
        )
        print(f"benchmark: clip {index} {key} {upscale_mode} {length_mode} {height}x{width} trilinear {metrics}", flush=True)
    manifest["trilinear"] = mean_metrics([clip["trilinear"] for clip in manifest["clips"]])
    manifest["trilinear_by_mode"] = means_by_mode([clip["trilinear"] for clip in manifest["clips"]], manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1))


def to_video(frames: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    args:
        frames: [T, H, W, 3], channel_order: RGB, dtype: uint8
    returns:
        video: [1, 3, T, H, W], pixel_values: [0...1], dtype: torch.float32
    """
    return frames.to(device).permute(3, 0, 1, 2)[None].float() / 255.0


def to_uint8_frames(video: torch.Tensor) -> torch.Tensor:
    """
    args:
        video: [1, 3, T, H, W], pixel_values: [0...1]
    returns:
        frames: [T, H, W, 3], dtype: uint8, cpu
    """
    return video[0].clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 3, 0).contiguous().cpu()


@torch.no_grad()
def decoded_uint8(vae: MiniMaxH3VAE, latents: torch.Tensor) -> np.ndarray:
    """
    args:
        latents: [24, T, h, w]
    returns:
        frames: [T_pixels, 16h, 16w, 3], dtype: uint8
    """
    video = vae.decode(latents[None].to(vae.mean.device)).float().clamp(0, 1)
    return to_uint8_frames(video).numpy()


def trilinear_2x(low: torch.Tensor, target_frames: int, spatial: bool = True, temporal: bool = True) -> torch.Tensor:
    """
    Output frame k at input time k / 2 (linear between input frames; temporal modes), bilinear 2x in space (spatial
    modes).

    args:
        low: [1, 3, T_s, h, w]
    returns:
        video: [1, 3, target_frames, s h, s w], s = 2 if spatial else 1
    """
    if temporal:
        times = torch.arange(target_frames, device=low.device) / 2
        first, second = times.floor().long(), times.ceil().long()
        weight = (times - first)[None, None, :, None, None]
        low = low[:, :, first] * (1 - weight) + low[:, :, second] * weight
    frames = low[:, :, :target_frames][0].permute(1, 0, 2, 3)
    if spatial:
        frames = functional.interpolate(frames, scale_factor=2, mode="bilinear", align_corners=False)
    return frames.permute(1, 0, 2, 3)[None]


@torch.no_grad()
def clip_metrics(
    prediction: torch.Tensor,
    ground_truth: torch.Tensor,
    latents_prediction: torch.Tensor | None,
    latents_target: torch.Tensor | None,
    device: torch.device,
) -> dict[str, float]:
    """
    args:
        prediction, ground_truth: [T, H, W, 3], dtype: uint8
        latents_prediction, latents_target: [24, T, h, w] or None
    """
    predicted = prediction.to(device).permute(0, 3, 1, 2).double() / 255.0  # [T, 3, H, W]
    truth = ground_truth.to(device).permute(0, 3, 1, 2).double() / 255.0
    mse = (predicted - truth).square().mean().item()
    low_predicted = functional.interpolate(predicted[0::2], scale_factor=0.5, mode="bilinear", antialias=True)
    low_truth = functional.interpolate(truth[0::2], scale_factor=0.5, mode="bilinear", antialias=True)
    metrics = {
        "psnr": 10.0 * np.log10(1.0 / max(mse, 1e-12)),
        "low_res_mse": 1e4 * (low_predicted - low_truth).square().mean().item(),
        "de00": ciede2000(rgb_to_lab(low_predicted.clamp(0, 1)), rgb_to_lab(low_truth.clamp(0, 1))).mean().item(),
        "temporal_mse": 1e4 * (predicted.diff(dim=0) - truth.diff(dim=0)).square().mean().item(),
    }
    if latents_prediction is not None:
        metrics["latent_mse"] = (latents_prediction.float().cpu() - latents_target.float().cpu()).square().mean().item()
    return metrics


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {name: float(np.mean([row[name] for row in rows if name in row])) for name in rows[0]}


def means_by_mode(rows: list[dict[str, float]], manifest: dict) -> dict[str, dict[str, float]]:
    """
    rows: per clip metrics in manifest order
    """
    modes = [clip.get("upscale_mode", "spatiotemporal") for clip in manifest["clips"]]
    return {
        mode: mean_metrics([row for row, clip_mode in zip(rows, modes) if clip_mode == mode])
        for mode in UPSCALE_MODES
        if mode in modes
    }


def save_video(frames: torch.Tensor, path: Path) -> None:
    """
    args:
        frames: [T, H, W, 3], dtype: uint8
    """
    count, height, width, _ = frames.shape
    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(VIDEO_FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(path),
    ]  # fmt: skip
    subprocess.run(command, input=frames.contiguous().numpy().tobytes(), check=True)


def load_snapshot_model(snapshot_path: Path, weights: str, device: torch.device) -> H3VideoUpscalerTransformer:
    metadata = json.loads(snapshot_path.with_suffix("").with_suffix(".json").read_text())
    config = ModelConfig(**metadata["model_config"])
    if metadata.get("architecture") == "H3VideoMultistepStudentTransformer":
        model = H3VideoMultistepStudentTransformer(config)
    elif metadata.get("architecture") == "H3VideoStudentTransformer":
        model = H3VideoStudentTransformer(config)
    else:
        model = H3VideoUpscalerTransformer(config, RESIDUAL_MEAN, RESIDUAL_STD)
    tensors = load_file(str(snapshot_path))
    state = {name[len(weights) + 1 :]: tensor for name, tensor in tensors.items() if name.startswith(f"{weights}.")}
    state |= {name[len("buffers.") :]: tensor for name, tensor in tensors.items() if name.startswith("buffers.")}
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)


def sample_snapshot(
    model: H3VideoUpscalerTransformer, source: torch.Tensor, target_frames: int,
    seed: int = 0, spatial: bool = True, steps: int | None = None,
) -> torch.Tensor:
    """Upscale [B,24,t,h,w] normalized latents to [B,24,target_frames,s*h,s*w] with the snapshot's native sampler."""
    if isinstance(model, H3VideoMultistepStudentTransformer):
        return multistep_upscale(model, source, target_frames, 1 if steps is None else steps, spatial=spatial, seed=seed)
    if steps is not None:
        raise ValueError("Custom step counts require a multistep student snapshot")
    if isinstance(model, H3VideoStudentTransformer):
        return single_step(model, source, target_frames, spatial=spatial, seed=seed)
    return upscale(model, source, target_frames, BENCHMARK_SAMPLER, hff=None, seed=seed, spatial=spatial)


@torch.no_grad()
def evaluate_snapshot(
    snapshot_path: Path, set_directory: Path, output_directory: Path, weights_list: list[str], device: torch.device
) -> dict[str, dict[str, float]]:
    """
    returns:
        weights name -> mean metrics; writes metrics.json and the videos into output_directory/<weights>/
    """
    vae = MiniMaxH3VAE(str(H3_VAE_DIRECTORY), device=device, dtype=torch.bfloat16)
    manifest = json.loads((set_directory / "manifest.json").read_text())
    results = {}
    for weights in weights_list:
        model = load_snapshot_model(snapshot_path, weights, device)
        directory = output_directory / weights
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for clip in manifest["clips"]:
            tensors = load_file(str(set_directory / f"clip_{clip['index']:02d}.safetensors"))
            latents_source = tensors["latents_source"][None].to(device)
            target_frames = tensors["latents_target"].shape[1]
            spatial = tensors["latents_target"].shape[-1] != latents_source.shape[-1]
            latents = sample_snapshot(
                model, latents_source, target_frames, seed=clip["index"], spatial=spatial
            )
            prediction = torch.from_numpy(decoded_uint8(vae, latents[0]))
            metrics = clip_metrics(prediction, tensors["ground_truth"], latents[0], tensors["latents_target"], device)
            rows.append(metrics)
            side_by_side = torch.cat([tensors["trilinear"], prediction, tensors["ground_truth"]], dim=2)
            mode = clip.get("upscale_mode", "spatiotemporal")
            name = f"clip_{clip['index']:02d}_{mode}_{clip['length_mode']}_{clip['height']}x{clip['width']}.mp4"
            save_video(side_by_side, directory / name)
        results[weights] = mean_metrics(rows) | {"by_mode": means_by_mode(rows, manifest), "clips": rows}
        (directory / "metrics.json").write_text(json.dumps(results[weights], indent=1))
        del model
        torch.cuda.empty_cache()
    return results


def summary_line(name: str, metrics: dict[str, float]) -> str:
    return f"| {name} | " + " | ".join(f"{metrics[metric]:.4g}" for metric in METRIC_NAMES if metric in metrics) + " |"


def watch(run_paths: RunPaths, set_directory: Path, device: torch.device) -> None:
    """
    Evaluates every new snapshot (raw and EMA) until the run writes training_done and all snapshots are done.
    """
    manifest = json.loads((set_directory / "manifest.json").read_text())
    summary_path = run_paths.benchmarks / "summary.md"
    run_paths.benchmarks.mkdir(parents=True, exist_ok=True)
    if not summary_path.exists():
        header = "| snapshot | " + " | ".join(METRIC_NAMES) + " |\n|" + "---|" * (len(METRIC_NAMES) + 1) + "\n"
        summary_path.write_text(header + summary_line("trilinear", manifest["trilinear"]) + "\n")
    writer = SummaryWriter(str(run_paths.tensorboard / "benchmark"))
    while True:
        snapshots = sorted(run_paths.snapshots.glob("*.safetensors"), key=lambda path: path.stem.split("_")[-1])
        pending = [path for path in snapshots if not (run_paths.benchmarks / path.stem / "done").exists()]
        for snapshot_path in pending:
            output_directory = run_paths.benchmarks / snapshot_path.stem
            results = evaluate_snapshot(snapshot_path, set_directory, output_directory, ["raw", "ema"], device)
            metadata = json.loads(snapshot_path.with_suffix(".json").read_text())
            with summary_path.open("a") as summary:
                for weights, metrics in results.items():
                    summary.write(summary_line(f"{snapshot_path.stem} {weights}", metrics) + "\n")
                    for metric in METRIC_NAMES:
                        writer.add_scalar(f"visual_{weights}/{metric}", metrics[metric], metadata["step"])
                    for mode, mode_metrics in metrics["by_mode"].items():
                        for metric in METRIC_NAMES:
                            writer.add_scalar(f"visual_{weights}_{mode}/{metric}", mode_metrics[metric], metadata["step"])
            writer.flush()
            (output_directory / "done").write_text(json.dumps(metadata))
            means = {w: {k: round(v, 4) for k, v in m.items() if k not in ("clips", "by_mode")} for w, m in results.items()}
            print(f"benchmark: {snapshot_path.stem} {json.dumps(means)}", flush=True)
        if run_paths.training_done.exists() and not pending:
            return
        time.sleep(WATCH_INTERVAL_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true")
    group.add_argument("--watch", action="store_true")
    group.add_argument("--snapshot", type=Path)
    parser.add_argument("--data-run-name", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--weights", nargs="+", default=["raw", "ema"])
    arguments = parser.parse_args()
    torch.cuda.set_device(arguments.gpu)
    device = torch.device("cuda", arguments.gpu)
    set_directory = data_run_paths(arguments.data_run_name).benchmark_set
    if arguments.build:
        build_benchmark_set(set_directory, device)
    elif arguments.watch:
        watch(training_run_paths(arguments.run_name), set_directory, device)
    else:
        output_directory = arguments.snapshot.parent.parent / "benchmarks" / arguments.snapshot.stem
        results = evaluate_snapshot(arguments.snapshot, set_directory, output_directory, arguments.weights, device)
        print(json.dumps({w: {k: v for k, v in m.items() if k != "clips"} for w, m in results.items()}, indent=1))


if __name__ == "__main__":
    main()
