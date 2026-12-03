"""
Encodes the datasets of autoresearch_7 (mean prediction bases for the H3 -> FLUX.2 translator and the FLUX.2 2x
upscaler).

Prerequisites: 4KLSDB sources from `scripts/data/download_flux2_sources.py 4klsdb --num-files 32` (~20k images in
`data/sources/4klsdb_1024`), Axis-V1 in `data/sources/axis-v1_1k`, the VAEs in `models/MiniMax-H3-Image/vae_diffusers` and
`models/FLUX.2-klein-4B/vae`.

Run (4 GPUs; rank 0 first builds both benchmarks with the autoresearch_3 / autoresearch_6 builders, an interrupted run
is resumed by the same command):
    torchrun --standalone --nproc_per_node=4 scripts/data/encode_ar7_datasets.py

Every image is center cropped and resized to 1024x1024 (`crop_maximal_rectangle`, antialiased); the 512 input of the
upscaler is its uint8 bilinear 2x downscale (cv2 INTER_LINEAR, as the benchmark). H3: fp32 released tiling, posterior
mode (batched tile encoder, exact). FLUX.2: bf16, posterior mean. All normalized with the wrapper statistics.

Training dataset `data/training/ar7_4klsdb_20k` (packed fp16 arrays, row i = sources.json entry i):
    latents_h3.npy          [N, 24, 64, 64]     translator condition
    latents_flux2.npy       [N, 32, 128, 128]   target of both tasks
    latents_flux2_512.npy   [N, 32, 64, 64]     upscaler condition
    done_<rank>.npy         [N] bool            rows written by a rank
"""

import importlib.util
import json
import os
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as distributed
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from stdev.data.image_tools import crop_maximal_rectangle
from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
    SOURCES_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.pipelines.wan2_1.comparison.dataset import list_source_images
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.minimax_h3_image_fast_encoder import BatchedTileH3Encoder
from stdev.vaes.minimax_h3_image_vae import MiniMaxH3ImageVAE

H3_VAE_PATH = MODELS_DIRECTORY / "MiniMax-H3-Image" / "vae_diffusers"
FLUX2_VAE_PATH = MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae"
TRAIN_SOURCE_DIRECTORY = SOURCES_DIRECTORY / "4klsdb_1024"
TRAIN_DIRECTORY = TRAINING_DATA_DIRECTORY / "ar7_4klsdb_20k"
H3_BENCHMARK_DIRECTORY = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_h3_flux2"
FLUX2_BENCHMARK_DIRECTORY = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_flux2_2x"

IMAGE_SIZE = 1024
LOW_RESOLUTION_SIZE = 512
BATCH_SIZE = 8
NUM_LOADER_WORKERS = 8
BARRIER_TIMEOUT = timedelta(hours=3)
ARRAY_SHAPES = {
    "latents_h3": (24, 64, 64),
    "latents_flux2": (32, 128, 128),
    "latents_flux2_512": (32, 64, 64),
}

RANK = int(os.environ.get("RANK", 0))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
DEVICE = f"cuda:{LOCAL_RANK}"


def load_script_module(name: str) -> object:
    specification = importlib.util.spec_from_file_location(name, REPOSITORY_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class SourceDataset(Dataset):
    """
    CPU side: reads a source image, crops it to 1024 and makes the bilinear 512 downscale.
    """

    def __init__(self, source_paths: list[Path], indices: list[int]) -> None:
        self.source_paths = source_paths
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict:
        """
        returns:
            index, valid, image: [1024, 1024, 3] uint8 RGB, image_512: [512, 512, 3] uint8 RGB
        """
        index = self.indices[position]
        image = cv2.imread(str(self.source_paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            return {
                "index": index,
                "valid": False,
                "image": torch.zeros(IMAGE_SIZE, IMAGE_SIZE, 3, dtype=torch.uint8),
                "image_512": torch.zeros(LOW_RESOLUTION_SIZE, LOW_RESOLUTION_SIZE, 3, dtype=torch.uint8),
            }
        image = crop_maximal_rectangle(image, IMAGE_SIZE, IMAGE_SIZE)
        image_512 = cv2.resize(image, (LOW_RESOLUTION_SIZE, LOW_RESOLUTION_SIZE), interpolation=cv2.INTER_LINEAR)
        return {
            "index": index,
            "valid": True,
            "image": torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
            "image_512": torch.from_numpy(cv2.cvtColor(image_512, cv2.COLOR_BGR2RGB)),
        }


def to_pixels(images: torch.Tensor) -> torch.Tensor:
    """
    args:
        images: [B, H, W, 3], channel_order: RGB, dtype: uint8
    returns:
        pixels: [B, 3, H, W], channel_order: RGB, pixel_values: [0...1], dtype: torch.float32, on DEVICE
    """
    return images.to(DEVICE).permute(0, 3, 1, 2).float() / 255.0


def open_arrays(num_samples: int, mode: str) -> dict[str, np.memmap]:
    return {
        name: np.lib.format.open_memmap(
            TRAIN_DIRECTORY / f"{name}.npy", mode=mode, dtype=np.float16, shape=(num_samples, *shape)
        )
        for name, shape in ARRAY_SHAPES.items()
    }


@torch.no_grad()
def encode_train_sources(
    h3_encoder: BatchedTileH3Encoder, flux2_vae: Flux2VAE, source_paths: list[Path], arrays: dict[str, np.memmap]
) -> None:
    done_path = TRAIN_DIRECTORY / f"done_{RANK}.npy"
    done = np.load(done_path) if done_path.exists() else np.zeros(len(source_paths), dtype=bool)
    pending = [index for index in range(RANK, len(source_paths), WORLD_SIZE) if not done[index]]
    loader = DataLoader(
        SourceDataset(source_paths, pending), batch_size=BATCH_SIZE, num_workers=NUM_LOADER_WORKERS, pin_memory=True
    )
    for batch_number, batch in enumerate(tqdm(loader, desc=f"encode [rank {RANK}]", position=RANK)):
        pixels = to_pixels(batch["image"])  # [B, 3, 1024, 1024]
        pixels_512 = to_pixels(batch["image_512"])  # [B, 3, 512, 512]
        latents_h3 = h3_encoder.encode(pixels)  # [B, 24, 64, 64]
        latents_flux2 = flux2_vae.encode(pixels)[:, :, 0]  # [B, 32, 128, 128]
        latents_flux2_512 = flux2_vae.encode(pixels_512)[:, :, 0]  # [B, 32, 64, 64]
        outputs = {
            "latents_h3": latents_h3.half().cpu().numpy(),
            "latents_flux2": latents_flux2.half().cpu().numpy(),
            "latents_flux2_512": latents_flux2_512.half().cpu().numpy(),
        }
        for sample, index in enumerate(batch["index"].tolist()):
            if not bool(batch["valid"][sample]):
                print(f"[rank {RANK}] unreadable source {source_paths[index]}", flush=True)
                continue
            for name, values in outputs.items():
                arrays[name][index] = values[sample]
            done[index] = True
        if batch_number % 50 == 0:
            for array in arrays.values():
                array.flush()
            np.save(done_path, done)
    for array in arrays.values():
        array.flush()
    np.save(done_path, done)


def main() -> None:
    if WORLD_SIZE > 1:
        distributed.init_process_group("nccl", timeout=BARRIER_TIMEOUT, device_id=torch.device(DEVICE))
    torch.cuda.set_device(DEVICE)
    h3_vae = MiniMaxH3ImageVAE(str(H3_VAE_PATH), device=DEVICE, dtype=torch.bfloat16)
    flux2_vae = Flux2VAE(str(FLUX2_VAE_PATH), device=DEVICE, dtype=torch.bfloat16)
    h3_encoder = BatchedTileH3Encoder(h3_vae, use_bfloat16=False, compile_encoder=False)

    source_paths = list_source_images(TRAIN_SOURCE_DIRECTORY)
    TRAIN_DIRECTORY.mkdir(parents=True, exist_ok=True)
    sources_path = TRAIN_DIRECTORY / "sources.json"
    if RANK == 0:
        if sources_path.exists():
            if json.loads(sources_path.read_text()) != [path.name for path in source_paths]:
                raise RuntimeError("source list changed since the arrays were created")
        else:
            open_arrays(len(source_paths), "w+")
            sources_path.write_text(json.dumps([path.name for path in source_paths]))
    if WORLD_SIZE > 1:
        distributed.barrier()
    arrays = open_arrays(len(source_paths), "r+")

    if RANK == 0:
        load_script_module("encode_h3_datasets").build_benchmark(h3_vae, flux2_vae, H3_BENCHMARK_DIRECTORY, None)
        load_script_module("encode_flux2_datasets").build_benchmark(flux2_vae, FLUX2_BENCHMARK_DIRECTORY, None)
    encode_train_sources(h3_encoder, flux2_vae, source_paths, arrays)
    if WORLD_SIZE > 1:
        distributed.barrier()
        distributed.destroy_process_group()
    if RANK == 0:
        done = np.zeros(len(source_paths), dtype=bool)
        for path in TRAIN_DIRECTORY.glob("done_*.npy"):
            done |= np.load(path)
        print(f"{int(done.sum())} / {len(source_paths)} samples encoded", flush=True)


if __name__ == "__main__":
    main()
