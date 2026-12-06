"""
Encodes the datasets of autoresearch 8 (MiniMax-H3 video latent upscaler, 256x256x22 -> 512x512x39) from vk-50k clips
(R2 bucket `vk-50k`, 1024x1024, 129 frames, 24 fps) with the full H3 video VAE and the tiny `taeh3`.

Run (all GPUs; an interrupted run is resumed by the same command, finished clips are skipped):
    torchrun --standalone --nproc_per_node=8 scripts/data/encode_h3_video_datasets.py
Quick check into `dev/smoke_h3_video_dataset`:
    python scripts/data/encode_h3_video_datasets.py --smoke
Only the 1,000-clip square benchmark set:
    python scripts/data/encode_h3_video_datasets.py --main-only

Selection: the sorted mp4 keys are shuffled with a fixed seed; the first 1000 are the benchmark, the next 5000 the
training set (vk-50k has no source-video ids, so benchmark and training clips can come from the same source video).
Each clip gets one 43-frame window (seeded per clip) of consecutive 24 fps frames:
    high resolution target  frames 0..38 (39 frames, 24 fps), 512x512        -> latents [24, 12, 32, 32]
    low resolution input    frames 0, 2, ..., 42 (22 frames, 12 fps), 256x256 -> latents [24, 7, 16, 16]
    low resolution 39       frames 0..38, 256x256 (benchmark only, spatial-only baselines) -> [24, 12, 16, 16]
Output frame k is at the time of input frame k / 2 (exact 2x frame rate); the input covers 4 more frames at the end
(H3 needs T = 5 + 17n, so 22 and 39 frames cannot span the same time at exactly 2x).
Resizing: cv2 INTER_AREA from 1024. The full VAE runs with the released tiling, encoder fp32 (posterior mode).

Offsize benchmark (window padding question): the first 200 benchmark clips, same window, center crop 1024 x 704
(aspect 13 : 9 rounded) resized to 416x288 (target latents 26x18) and 208x144 (input latents 13x9), full VAE only.

Layout (safetensors, latents fp16, normalized with the wrapper statistics):
    data/training/h3video_vk50k_5k/<clip>.safetensors
        full_256_22 [24, 7, 16, 16], full_512_39 [24, 12, 32, 32], tiny_256_22, tiny_512_39, hff_512_39 [1]
    data/benchmarks/vk50k_1k_h3_video/latents/<clip>.safetensors   the same + full_256_39, tiny_256_39
    data/benchmarks/vk50k_1k_h3_video/pixels/<clip>.npy            [39, 512, 512, 3] uint8 RGB ground truth
    data/benchmarks/vk50k_200_h3_video_offsize/latents/<clip>.safetensors   full_208x144_22, full_416x288_39
    data/benchmarks/vk50k_200_h3_video_offsize/pixels/<clip>.npy  [39, 288, 416, 3] uint8 RGB
    <set>/manifest.json (written by rank 0 at the end): ordered clip names, keys, window starts
"""

import argparse
import json
import os
import random
import tempfile
from datetime import timedelta
from pathlib import Path

import boto3
import cv2
import numpy as np
import torch
import torch.distributed as distributed
from botocore.config import Config
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    MODELS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.storage.environment import load_env_file
from stdev.vaes.minimax_h3_vae import MiniMaxH3VAE
from stdev.vaes.tiny_minimax_h3_vae import TinyMiniMaxH3VAE

BUCKET = "vk-50k"
SELECTION_SEED = 8
NUM_BENCHMARK = 1000
NUM_TRAIN = 5000
NUM_OFFSIZE = 200
WINDOW_FRAMES = 43
HIGH_FRAMES = 39
HIGH_SIZE = 512
LOW_SIZE = 256
OFFSIZE_CROP = (1024, 704)
OFFSIZE_HIGH = (416, 288)
OFFSIZE_LOW = (208, 144)
FULL_VAE_PATH = MODELS_DIRECTORY / "MiniMax-H3" / "vae"
TINY_VAE_PATH = MODELS_DIRECTORY / "taeh3.safetensors"
TRAIN_DIRECTORY = TRAINING_DATA_DIRECTORY / "h3video_vk50k_5k"
BENCHMARK_DIRECTORY = BENCHMARK_DATA_DIRECTORY / "vk50k_1k_h3_video"
OFFSIZE_DIRECTORY = BENCHMARK_DATA_DIRECTORY / "vk50k_200_h3_video_offsize"


def build_s3_client() -> "boto3.client":
    load_env_file()
    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["S3_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(retries={"max_attempts": 8, "mode": "standard"}, connect_timeout=10, read_timeout=120),
    )


def select_clips() -> list[dict]:
    """
    returns:
        clips: [{"name", "key", "start", "split"}], benchmark first (manifest order), then train
    """
    client = build_s3_client()
    keys: list[str] = []
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix="videos/"):
        keys.extend(item["Key"] for item in page.get("Contents", []) if item["Key"].endswith(".mp4"))
    keys.sort()
    generator = random.Random(SELECTION_SEED)
    generator.shuffle(keys)
    clips = []
    for index, key in enumerate(keys[: NUM_BENCHMARK + NUM_TRAIN]):
        clip_generator = random.Random(f"{SELECTION_SEED}:{key}")
        clips.append(
            {
                "name": Path(key).stem,
                "key": key,
                "start": clip_generator.randint(0, 129 - WINDOW_FRAMES),
                "split": "benchmark" if index < NUM_BENCHMARK else "train",
                "offsize": index < NUM_OFFSIZE,
            }
        )
    return clips


def read_window(path: Path, start: int) -> np.ndarray | None:
    """
    returns:
        frames: [WINDOW_FRAMES, 1024, 1024, 3], channel_order: RGB, dtype: uint8, or None if the clip is too short
    """
    capture = cv2.VideoCapture(str(path))
    frames = []
    index = 0
    while len(frames) < WINDOW_FRAMES:
        is_read, frame = capture.read()
        if not is_read:
            break
        if index >= start:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        index += 1
    capture.release()
    return np.stack(frames) if len(frames) == WINDOW_FRAMES else None


def resize_frames(frames: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.stack([cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA) for frame in frames])


def center_crop(frames: np.ndarray, width: int, height: int) -> np.ndarray:
    top = (frames.shape[1] - height) // 2
    left = (frames.shape[2] - width) // 2
    return frames[:, top : top + height, left : left + width]


class ClipDataset(Dataset):
    """
    CPU side: downloads a clip, reads its window and builds every pixel version of it.
    """

    def __init__(self, clips: list[dict]) -> None:
        self.clips = clips
        self.client = None

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, position: int) -> dict:
        """
        returns:
            position, valid, and uint8 RGB frame stacks [T, H, W, 3]: high_39, low_22, low_39 (+ offsize_high_39,
            offsize_low_22 for offsize clips)
        """
        if self.client is None:
            self.client = build_s3_client()
        clip = self.clips[position]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            self.client.download_file(BUCKET, clip["key"], str(path))
            frames = read_window(path, clip["start"])
        if frames is None:
            return {"position": position, "valid": False}
        sample = {
            "position": position,
            "valid": True,
            "high_39": torch.from_numpy(resize_frames(frames[:HIGH_FRAMES], HIGH_SIZE, HIGH_SIZE)),
            "low_22": torch.from_numpy(resize_frames(frames[0:WINDOW_FRAMES:2], LOW_SIZE, LOW_SIZE)),
            "low_39": torch.from_numpy(resize_frames(frames[:HIGH_FRAMES], LOW_SIZE, LOW_SIZE)),
        }
        if clip["offsize"]:
            cropped = center_crop(frames, *OFFSIZE_CROP)
            sample["offsize_high_39"] = torch.from_numpy(resize_frames(cropped[:HIGH_FRAMES], *OFFSIZE_HIGH))
            sample["offsize_low_22"] = torch.from_numpy(resize_frames(cropped[0:WINDOW_FRAMES:2], *OFFSIZE_LOW))
        return sample


def to_video(frames: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    args:
        frames: [T, H, W, 3], channel_order: RGB, dtype: uint8
    returns:
        video: [1, 3, T, H, W], pixel_values: [0...1], dtype: torch.float32
    """
    return frames.to(device).permute(3, 0, 1, 2)[None].float() / 255.0


def output_paths(clip: dict, root_train: Path, root_benchmark: Path, root_offsize: Path) -> list[Path]:
    if clip["split"] == "train":
        return [root_train / f"{clip['name']}.safetensors"]
    paths = [root_benchmark / "latents" / f"{clip['name']}.safetensors", root_benchmark / "pixels" / f"{clip['name']}.npy"]
    if clip["offsize"]:
        paths += [
            root_offsize / "latents" / f"{clip['name']}.safetensors",
            root_offsize / "pixels" / f"{clip['name']}.npy",
        ]
    return paths


def save_tensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    save_file({name: tensor.contiguous().cpu() for name, tensor in tensors.items()}, str(temporary_path))
    temporary_path.rename(path)


def save_pixels(frames: torch.Tensor, path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp.npy")
    np.save(temporary_path, frames.numpy())
    temporary_path.rename(path)


@torch.no_grad()
def encode_clip(
    sample: dict, clip: dict, full: MiniMaxH3VAE, tiny: TinyMiniMaxH3VAE, device: torch.device, paths: list[Path]
) -> None:
    def encode(vae: MiniMaxH3VAE | TinyMiniMaxH3VAE, key: str) -> torch.Tensor:
        return vae.encode(to_video(sample[key][0], device))[0].half()

    high = to_video(sample["high_39"][0], device)
    tensors = {
        "full_256_22": encode(full, "low_22"),
        "full_512_39": full.encode(high)[0].half(),
        "tiny_256_22": encode(tiny, "low_22"),
        "tiny_512_39": tiny.encode(high)[0].half(),
        "hff_512_39": estimate_immerkaer(high).float().cpu(),
    }
    if clip["split"] == "benchmark":
        tensors["full_256_39"] = encode(full, "low_39")
        tensors["tiny_256_39"] = encode(tiny, "low_39")
    save_tensors(tensors, paths[0])
    if clip["split"] == "benchmark":
        save_pixels(sample["high_39"][0], paths[1])
    if clip["offsize"]:
        offsize = {
            "full_208x144_22": encode(full, "offsize_low_22"),
            "full_416x288_39": encode(full, "offsize_high_39"),
        }
        save_tensors(offsize, paths[2])
        save_pixels(sample["offsize_high_39"][0], paths[3])


def write_manifests(
    clips: list[dict], benchmark_directory: Path, offsize_directory: Path, train_directory: Path, main_only: bool = False
) -> None:
    for directory, selected in (
        (benchmark_directory, [clip for clip in clips if clip["split"] == "benchmark"]),
        (offsize_directory, [clip for clip in clips if clip["offsize"]]),
        (train_directory, [clip for clip in clips if clip["split"] == "train"]),
    ):
        if main_only and directory != benchmark_directory:
            continue
        present = [
            clip
            for clip in selected
            if (directory / "latents" / f"{clip['name']}.safetensors").exists()
            or (directory / f"{clip['name']}.safetensors").exists()
        ]
        manifest = {
            "source": f"R2 {BUCKET}",
            "selection_seed": SELECTION_SEED,
            "window_frames": WINDOW_FRAMES,
            "clips": [{key: clip[key] for key in ("name", "key", "start")} for clip in present],
            "missing": [clip["name"] for clip in selected if clip not in present],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"{directory}: {len(present)} clips, {len(manifest['missing'])} missing", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Encodes the AR8 H3 video datasets from vk-50k.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--smoke", action="store_true", help="A few clips into dev/smoke_h3_video_dataset.")
    selection.add_argument("--main-only", action="store_true", help="Only the 1,000-clip square benchmark set.")
    arguments = parser.parse_args()

    is_distributed = "RANK" in os.environ
    if is_distributed:
        distributed.init_process_group("gloo", timeout=timedelta(hours=6))
        rank, world_size = distributed.get_rank(), distributed.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world_size, local_rank = 0, 1, 0
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    if arguments.smoke:
        root = DEV_DIRECTORY / "smoke_h3_video_dataset"
        train_directory, benchmark_directory, offsize_directory = root / "train", root / "benchmark", root / "offsize"
    else:
        train_directory, benchmark_directory, offsize_directory = TRAIN_DIRECTORY, BENCHMARK_DIRECTORY, OFFSIZE_DIRECTORY
    directories = [benchmark_directory / "latents", benchmark_directory / "pixels"]
    if not arguments.main_only:
        directories.extend((train_directory, offsize_directory / "latents", offsize_directory / "pixels"))
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    clips = select_clips()
    if arguments.smoke:
        clips = clips[:2] + clips[NUM_BENCHMARK : NUM_BENCHMARK + 2]
    elif arguments.main_only:
        clips = [dict(clip, offsize=False) for clip in clips if clip["split"] == "benchmark"]
    todo = [
        position
        for position, clip in enumerate(clips)
        if not all(path.exists() for path in output_paths(clip, train_directory, benchmark_directory, offsize_directory))
    ]
    mine = [position for position in todo if position % world_size == rank]
    print(f"rank {rank}: {len(mine)} of {len(todo)} remaining clips", flush=True)

    full = MiniMaxH3VAE(str(FULL_VAE_PATH), device=device, dtype=torch.bfloat16)
    tiny = TinyMiniMaxH3VAE(str(TINY_VAE_PATH), device=device)
    loader = DataLoader(
        torch.utils.data.Subset(ClipDataset(clips), mine),
        batch_size=1,
        num_workers=6,
        prefetch_factor=4,
        persistent_workers=False,
    )
    failed = 0
    for sample in tqdm(loader, disable=rank != 0, desc="encode"):
        clip = clips[int(sample["position"])]
        if not bool(sample["valid"]):
            failed += 1
            print(f"rank {rank}: {clip['key']} too short, skipped", flush=True)
            continue
        encode_clip(sample, clip, full, tiny, device, output_paths(clip, train_directory, benchmark_directory, offsize_directory))
    print(f"rank {rank}: done, {failed} failed", flush=True)

    if is_distributed:
        distributed.barrier()
    if rank == 0:
        write_manifests(clips, benchmark_directory, offsize_directory, train_directory, main_only=arguments.main_only)
    if is_distributed:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
