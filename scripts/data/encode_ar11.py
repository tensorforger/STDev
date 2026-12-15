"""AR11 clean 512→1024 upscaling and matched 1024² translator pairs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.data.image_tools import crop_maximal_rectangle
from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    EXPORTS_DIRECTORY,
    SOURCES_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.pipelines.wan2_1.comparison.dataset import list_source_images
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE
from stdev.weights import WEIGHTS_BY_NAME, weight_path

AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae"
TRAIN = TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k"
PHOTOS = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k"
TEACHER = EXPORTS_DIRECTORY / "steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors"


def prepare_axis() -> None:
    """Match the canonical AR03 OpenCV crop and bilinear source."""
    folder = SOURCES_DIRECTORY / "axis-v1_1k"
    files = list_source_images(folder)
    assert len(files) == 1000, len(files)
    for name in ("ground_truth", "low_resolution"):
        (AXIS / name).mkdir(parents=True, exist_ok=True)
    pixels = np.lib.format.open_memmap(AXIS / "rgb.npy", "w+", np.uint8, (1000, 1024, 1024, 3))

    def convert(item: tuple[int, Path]) -> None:
        index, path = item
        image = crop_maximal_rectangle(cv2.imread(str(path)), 1024, 1024)
        pixels[index] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        low = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
        for directory, data in (("ground_truth", image), ("low_resolution", low)):
            assert cv2.imwrite(str(AXIS / directory / f"{index:04d}.png"), data)

    with ThreadPoolExecutor(20) as pool:
        list(pool.map(convert, enumerate(files)))
    pixels.flush()
    manifest = dict(
        sample_names=[f"{i:04d}" for i in range(len(files))],
        source_paths=[str(path.relative_to(folder)) for path in files],
    )
    (AXIS / "manifest.json").write_text(json.dumps(manifest, indent=2))


def codec(name: str) -> torch.nn.Module:
    if name == "ay":
        return SteppeRGBAVAE(TEACHER).model.rgb
    if name == "flux":
        from stdev.vaes.flux_2_vae import Flux2VAE

        return Flux2VAE(
            str(WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory), dtype=torch.bfloat16
        )
    from stdev.vaes.qwen_image_2_1_vae import QwenImage21VAE

    return QwenImage21VAE(str(weight_path("qwen_image_2_1_vae").parent), dtype=torch.bfloat16)


@torch.inference_mode()
def encode(name: str, model: torch.nn.Module, path: Path, destination: Path, count: int) -> None:
    """Save aligned posterior means as NCHW arrays in shard order."""
    images = np.load(path, mmap_mode="r")[:count]
    size = 2 if name == "qwen" else 4
    outputs = {}
    for start in range(0, len(images), size):
        batch = images[start : start + size]
        pixels = torch.tensor(batch, device="cuda").permute(0, 3, 1, 2).float() / 255
        if name == "qwen":
            pixels = torch.cat((pixels, torch.ones_like(pixels[:, :1])), 1)
        codes = {name: model.encode(pixels)[:, :, 0]}
        if name == "ay":
            low = np.stack(
                [cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR) for image in batch]
            )
            source = torch.tensor(low, device="cuda").permute(0, 3, 1, 2).float() / 255
            codes["low"] = model.encode(source)[:, :, 0]
        for key, tensor in codes.items():
            if key not in outputs:
                target = destination / f"{key}_{path.stem}.tmp"
                dtype = np.float32 if destination == AXIS else np.float16
                outputs[key] = np.lib.format.open_memmap(
                    target, "w+", dtype, (len(images), *tensor.shape[1:])
                )
            outputs[key][start : start + size] = tensor.cpu().numpy()
    for array in outputs.values():
        array.flush()
        target = Path(array.filename)
        target.replace(target.with_suffix(".npy"))
    print(name, path.stem, len(images), torch.cuda.max_memory_allocated() // 2**20, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "ay", "flux", "qwen"])
    parser.add_argument("--axis", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--shards", type=int, default=32)
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    name = arguments.action
    if name == "prepare":
        prepare_axis()
        return
    model = codec(name).eval().requires_grad_(False)
    if arguments.axis:
        encode(name, model, AXIS / "rgb.npy", AXIS, 1000)
        return
    TRAIN.mkdir(exist_ok=True, parents=True)
    for index in range(arguments.rank, arguments.shards, arguments.world_size):
        path = PHOTOS / f"{index:03d}.npy"
        assert len(np.load(path, mmap_mode="r")) == 629
        if all(
            (TRAIN / f"{key}_{index:03d}.npy").exists()
            for key in (("ay", "low") if name == "ay" else (name,))
        ):
            continue
        encode(name, model, path, TRAIN, 20000 - 629 * index)


if __name__ == "__main__":
    main()
