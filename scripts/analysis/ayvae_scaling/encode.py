"""Encode variable-sized, aligned AyVAE pairs. Opaque alpha is shared only at identical shapes."""

import argparse
import json
import os
import random
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from stdev.data.corruption import downscale_variant, draw_jpeg_quality, draw_variant
from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import EXPORTS_DIRECTORY, SOURCES_DIRECTORY
from stdev.pipelines.ayvae.scaling import DATA
from stdev.pipelines.h3_translator.pretrain.corruption import draw_target_size, large_crop_region
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

TEACHER = EXPORTS_DIRECTORY / "steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors"
RAW = SOURCES_DIRECTORY / "ayvae_scaling"
NAMES = ("4klsdb", "prism", "relaion", "danbooru")


def pixels(path: Path) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Decode and crop straight RGB(A). Only the low resolution image can be corrupted."""
    layer = path.parent.parent.name == "prism"
    generator = random.Random(path.stem)
    try:
        image = cv2.imdecode(
            np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED if layer else cv2.IMREAD_COLOR
        )
        if (
            image is None
            or image.dtype != np.uint8
            or min(image.shape[:2]) < (300 if layer else 512)
        ):
            return None
        if layer and (
            image.ndim != 3
            or image.shape[-1] != 4
            or image[..., 3].min() == 255
            or image[..., 3].max() == 0
        ):
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA if layer else cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        if min(height, width) < 512:
            ratio = 512 / min(height, width)
            image = cv2.resize(
                image, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_CUBIC
            )
            height, width = image.shape[:2]
        width, height = draw_target_size(width, height, generator)
        crop = large_crop_region(image, width, height, generator)
        target = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        if layer and (target[..., 3].min() == 255 or target[..., 3].max() == 0):
            return None
        variant = draw_variant(generator)
        source = downscale_variant(
            np.ascontiguousarray(target[..., :3]), variant, draw_jpeg_quality(generator)
        )
        if layer:
            alpha = cv2.resize(
                target[..., 3], (width // 2, height // 2), interpolation=cv2.INTER_LINEAR
            )
            source = np.dstack([source, alpha])
        return source, target, variant
    except cv2.error:
        return None


def save(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Write one raw BF16 [1,C,h,w] mean per resolution and optional FP32 [1] HFF."""
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    save_file({name: value.cpu().contiguous() for name, value in tensors.items()}, temporary)
    temporary.replace(path)


def pairs(paths: list[Path]) -> Iterator:
    with ThreadPoolExecutor(6) as pool:
        pending = deque()
        for path in paths:
            pending.append((path, pool.submit(pixels, path)))
            if len(pending) >= 16:
                path, future = pending.popleft()
                yield path, future.result()
        for path, future in pending:
            yield path, future.result()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rank", type=int)
    parser.add_argument("world", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--remove", action="store_true")
    parser.add_argument("--names", nargs="+", default=NAMES)
    options = parser.parse_args()
    cv2.setNumThreads(1)
    model = SteppeRGBAVAE(TEACHER).model
    (DATA / "opaque").mkdir(parents=True, exist_ok=True)
    for name in options.names:
        directory = DATA / name
        directory.mkdir(parents=True, exist_ok=True)
        known = {p.stem for p in directory.glob("*.safetensors")}
        rejected = {p.stem for p in directory.glob("*.reject")}

        def local(key: str) -> bool:
            return int(key[:12], 16) % options.world == options.rank

        paths = sorted(
            p
            for p in (RAW / name / "images").glob("*.bin")
            if local(p.stem) and p.stem not in known and p.stem not in rejected
        )
        limit = options.count // options.world - sum(local(key) for key in known)
        if limit <= 0:
            continue
        count = total = 0
        start = time.monotonic()
        cached = {p.stem for p in (DATA / "opaque").glob("*.safetensors")}
        with (DATA / f"records_{options.rank}_{os.getpid()}.jsonl").open(
            "a", buffering=1
        ) as records:
            for path, item in pairs(paths[: limit + max(100, limit // 4)]):
                if item is None:
                    (directory / (path.stem + ".reject")).touch()
                    continue
                source, target, variant = item
                codes = {}
                for key, array in (("source", source), ("target", target)):
                    values = (
                        torch.from_numpy(np.require(array, requirements=["W"]))
                        .cuda()
                        .permute(2, 0, 1)[None]
                        .float()
                        / 255
                    )
                    if key == "target":
                        codes["hff"] = estimate_immerkaer(values)
                    if values.shape[1] == 4:
                        latent = model.encode(values)
                    else:
                        latent = model.rgb.encode(values)
                        height, width = array.shape[:2]
                        shape = f"{height}_{width}"
                        if shape not in cached:
                            opacity = model.alpha.encode(torch.ones_like(values[:, :1]))
                            save(
                                DATA / "opaque" / f"{shape}.safetensors",
                                {"alpha": opacity[:, :, 0].bfloat16()},
                            )
                            cached.add(shape)
                    codes[key] = latent[:, :, 0].bfloat16()
                height, width = target.shape[:2]
                save(directory / (path.stem + ".safetensors"), codes)
                records.write(
                    json.dumps([name, path.stem, height, width, variant, codes["hff"].item()])
                    + "\n"
                )
                if options.remove:
                    path.unlink()
                count += 1
                total += height * width // 64
                if count % 250 == 0 or count == limit:
                    elapsed = time.monotonic() - start
                    print(
                        name,
                        count,
                        total,
                        round(count / elapsed, 3),
                        round(total / elapsed),
                        round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        flush=True,
                    )
                if count >= limit:
                    break
        print("done", name, count, total, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main()
