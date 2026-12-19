"""Aligned source and Ay latent pairs for RGB and RGBA translation."""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional

from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import PAIR_CACHE_DIRECTORY, SOURCES_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import AXIS, TEACHER, write_json
from stdev.pipelines.ayvae.rgb_source import SOURCES, encode_rgb, load_rgb, pair_root
from stdev.pipelines.ayvae.rgba_source import encode_source, load_source
from stdev.pipelines.ayvae.translator import ROOT as FLUX
from stdev.pipelines.ayvae.translator_crops import render
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE


def plan(root: Path) -> None:
    rng = random.Random(931)
    files = list(map(Path, (FLUX / "inputs.txt").read_text().splitlines()))
    layers = sorted((SOURCES_DIRECTORY / "ayvae_scaling/prism/images").glob("*.bin"))
    rng.shuffle(layers)
    reserved = layers[:64]
    val = [
        str(p) for i in range(8) for p in (reserved[i * 8 : i * 8 + 8] + files[i * 8 : i * 8 + 8])
    ]
    pool = layers[64:]
    rng.shuffle(pool)
    index = 0

    def layer() -> str:
        nonlocal index
        path = pool[index % len(pool)]
        index += 1
        return str(path)

    rows = json.loads((FLUX / "multi/plan.json").read_text())["records"]
    for row in rows:
        n = len(row["files"])
        candidates = [i for i, p in enumerate(row["files"]) if Path(p).parent.name == "prism"]
        extra = sorted(set(range(n)) - set(candidates))
        rng.shuffle(extra)
        for i in (candidates + extra)[: n // 4]:
            row["files"][i] = layer()
    rgb = sorted(set(files[128:])) + sorted((FLUX / "multi/danbooru").glob("*.bin"))
    rng.shuffle(rgb)
    square = [str(p) for p in rgb[:9216]] + [layer() for _ in range(3072)]
    assert len(square) == 12288
    rng.shuffle(square)
    rows.append(dict(h=1024, w=1024, files=val + square))
    assert not {Path(p).stem for p in val} & {
        Path(p).stem for p in square + [p for r in rows[:-1] for p in r["files"]]
    }
    write_json(root / "plan.json", dict(records=rows))


def prepare(path: str, h: int, w: int, seed: int) -> np.ndarray:
    """Produce straight RGBA uint8 [H,W,4], resampling color premultiplied by alpha."""
    if Path(path).parts[-3] != "prism":
        return cv2.cvtColor(render(path, h, w, seed), cv2.COLOR_RGB2RGBA)
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError(path)
    rng = random.Random(seed)
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255
    image[:, :, :3] *= image[:, :, 3:]
    height, width = image.shape[:2]
    scale = min(h / height, w / width) * rng.uniform(0.72, 1.0)
    ch, cw = max(1, round(height * scale)), max(1, round(width * scale))
    image = cv2.resize(
        image, (cw, ch), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    image[:, :, :3] /= np.maximum(image[:, :, 3:], 1e-6)
    canvas = np.zeros((h, w, 4), np.uint8)
    y, x = rng.randrange(h - ch + 1), rng.randrange(w - cw + 1)
    canvas[y : y + ch, x : x + cw] = (image.clip(0, 1) * 255).round().astype(np.uint8)
    return canvas


@torch.inference_mode()
def encode(root: Path, ming: bool, name: str | None) -> None:

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    cv2.setNumThreads(1)
    codec = load_rgb(name) if name else load_source(ming)
    width = SOURCES[name][-1] if name else 64
    channels = width // 4 + (32 if name else 48)
    ay = SteppeRGBAVAE(TEACHER)
    if name:
        ay = ay.model.rgb
    records = json.loads((root / "plan.json").read_text())["records"]
    with ThreadPoolExecutor(2) as pool:
        for idx in reversed(range(len(records))):
            row = records[idx]
            h, w = row["h"], row["w"]
            if (rank + idx) % 2:
                h, w = w, h
            files = row["files"][rank::8]
            dest = root / f"{idx}_{rank}.npy"
            flag = root / f"{idx}_{rank}_hff.npy"
            if flag.exists():
                continue
            output = np.lib.format.open_memmap(
                dest, "w+", np.float16, (len(files), channels, h // 8, w // 8)
            )
            features = np.empty(len(files), np.float32)
            size = max(1, min(4, 2097152 // (h * w)))
            if name in ("h3image", "wan21", "dinac3"):
                size = max(1, size // 2)
            transparent = 0
            for start in range(0, len(files), size):
                tasks = [
                    pool.submit(prepare, files[i], h, w, idx * 100000 + i * 8 + rank)
                    for i in range(start, min(len(files), start + size))
                ]
                images = np.stack([f.result() for f in tasks])
                pixels = torch.tensor(images, device="cuda").permute(0, 3, 1, 2).float() / 255
                if not name and idx == len(records) - 1 and start < 16:
                    np.save(root / f"validation_{rank}_{start}.npy", images)
                alpha = pixels[:, 3]
                transparent += int(
                    ((alpha.amin((1, 2)) < 0.99) & (alpha.amax((1, 2)) > 0.01)).sum()
                )
                if name:
                    generator = torch.Generator(device="cuda").manual_seed(
                        100000 * idx + start * 8 + rank
                    )
                    background = torch.rand(
                        (len(pixels), 3, 1, 1), generator=generator, device="cuda"
                    )
                    pixels = torch.lerp(background, pixels[:, :3], pixels[:, 3:])
                    source = encode_rgb(codec, pixels)
                    target = ay.encode(pixels)
                else:
                    source = encode_source(codec, pixels)
                    target = ay.encode_raw(pixels)
                codes = torch.cat([functional.pixel_shuffle(source, 2), target[:, :, 0]], 1).half()
                assert codes.shape[1] == channels
                assert torch.isfinite(codes).all()
                output[start : start + size] = codes.cpu().numpy()
                features[start : start + size] = estimate_immerkaer(pixels).flatten().cpu().numpy()
            output.flush()
            assert np.isfinite(features).all()
            np.save(flag, features)
            print(rank, idx, h, w, len(files), transparent, flush=True)
    rgb = np.load(AXIS / "rgb.npy", mmap_mode="r")
    axis = np.lib.format.open_memmap(
        root / f"axis{rank}.npy", "w+", np.float16, (125, width, 64, 64)
    )
    for i in range(0, 125, 2):
        pixels = (
            torch.tensor(rgb[rank + i * 8 : rank + (i + 2) * 8 : 8], device="cuda")
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        if name:
            axis[i : i + 2] = encode_rgb(codec, pixels).half().cpu().numpy()
            continue
        axis[i : i + 2] = (
            encode_source(codec, torch.cat([pixels, torch.ones_like(pixels[:, :1])], 1))
            .half()
            .cpu()
            .numpy()
        )
    assert np.isfinite(axis).all()
    axis.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--ming", action="store_true")
    parser.add_argument("--rgb", choices=SOURCES)
    args = parser.parse_args()
    root = (
        pair_root(args.rgb)
        if args.rgb
        else PAIR_CACHE_DIRECTORY / ("ayvae_ming_v1" if args.ming else "ayvae_qwen_v1")
    )
    root.mkdir(parents=True, exist_ok=True)
    if args.plan:
        plan(root)
    else:
        encode(root, args.ming, args.rgb)
