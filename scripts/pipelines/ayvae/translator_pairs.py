"""Encode matched FLUX.2 and Ay RGB pairs with source-disjoint validation."""

import argparse
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import PAIR_CACHE_DIRECTORY, SOURCES_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import AXIS, TEACHER
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE
from stdev.weights import WEIGHTS_BY_NAME


def crop(item: tuple[int, Path]) -> np.ndarray:
    index, path = item
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    if min(h, w) < 1024:
        image = cv2.resize(image, (round(w * 1024 / min(h, w)), round(h * 1024 / min(h, w))))
        h, w = image.shape[:2]
    rng = random.Random(index)
    y, x = rng.randrange(h - 1023), rng.randrange(w - 1023)
    return image[y : y + 1024, x : x + 1024, ::-1].copy()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", action="store_true")
    extra = parser.parse_args().extra
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    cv2.setNumThreads(1)
    root = PAIR_CACHE_DIRECTORY / "ayvae_flux_v1"
    flux = Flux2VAE(
        str(WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory), dtype=torch.bfloat16
    )
    ay = SteppeRGBAVAE(TEACHER).model.rgb
    files = sorted(
        path
        for path in (SOURCES_DIRECTORY / "ayvae_scaling").glob("*/images/*.bin")
        if "prism" not in str(path)
    )
    rng = random.Random(175)
    rng.shuffle(files)
    files = files[:128] + (files[128:] * 2)[:8192]
    assert len(files) == 8320
    if extra:
        assert files == list(map(Path, (root / "inputs.txt").read_text().splitlines()))
        files = files[128:]
    elif rank == 0:
        (root / "inputs.txt").write_text("\n".join(map(str, files)))
    axis = np.load(AXIS / "rgb.npy", mmap_mode="r")
    for name, count in [("extra", 1024)] if extra else [("axis", 125), ("pairs", 1040)]:
        array = np.lib.format.open_memmap(
            root / f"{name}{rank}.npy",
            "w+",
            np.float16,
            (count, 32 if name == "axis" else 64, 128, 128),
        )
        hff = np.zeros(count, np.float32)
        with ThreadPoolExecutor(3) as pool:
            for start in range(0, count, 2):
                ids = [i * 8 + rank for i in range(start, min(start + 2, count))]
                images = (
                    axis[ids]
                    if name == "axis"
                    else np.stack(
                        list(pool.map(crop, [(i + 8320 if extra else i, files[i]) for i in ids]))
                    )
                )
                if extra:
                    images = images[:, :, ::-1].copy()
                pixels = torch.tensor(images, device="cuda").permute(0, 3, 1, 2).float() / 255
                source = flux.encode(pixels)[:, :, 0]
                if name != "axis":
                    source = torch.cat([source, ay.encode(pixels)[:, :, 0]], 1)
                    hff[start : start + 2] = estimate_immerkaer(pixels).flatten().cpu().numpy()
                array[start : start + 2] = source.half().cpu().numpy()
        np.save(root / f"{name}{rank}_hff.npy", hff)
        print(rank, name, "done", flush=True)


if __name__ == "__main__":
    main()
