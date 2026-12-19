"""Stage and encode multi-resolution same-image RGB translation pairs."""

import argparse
import hashlib
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import SOURCES_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import TEACHER, write_json
from stdev.pipelines.ayvae.translator import ROOT
from stdev.pipelines.ayvae.translator_crops import render
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE
from stdev.weights import WEIGHTS_BY_NAME

CACHE = ROOT / "multi"
SHAPES = [
    (512, 512),
    (384, 768),
    (320, 960),
    (512, 768),
    (448, 896),
    (640, 640),
    (512, 1024),
    (384, 1536),
    (640, 960),
    (768, 768),
    (768, 1024),
    (576, 1344),
    (896, 896),
    (640, 1600),
    (832, 1216),
    (1024, 1024),
    (768, 1536),
    (960, 1344),
    (1024, 1536),
    (1280, 1280),
    (832, 2112),
    (1024, 2048),
    (1280, 1792),
    (1536, 1536),
    (1280, 2304),
    (1536, 2048),
    (2048, 2048),
]


def stage() -> None:
    CACHE.mkdir(exist_ok=True)
    existing = list(map(Path, (ROOT / "inputs.txt").read_text().splitlines()))
    seen = {p.stem for p in existing}
    pools = {
        name: sorted(set(p for p in existing[128:] if p.parts[-3] == name))
        for name in ["4klsdb", "relaion"]
    }
    for name, column, limit in [("danbooru", "image", 7000), ("prism", "whole_image", 500)]:
        target = CACHE / name
        target.mkdir(exist_ok=True)
        selected = []
        for path in sorted((SOURCES_DIRECTORY / "ayvae_scaling" / name).rglob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(64, columns=[column]):
                for value in batch.column(0).to_pylist():
                    if isinstance(value, dict):
                        value = value["bytes"]
                    if not value:
                        continue
                    digest = hashlib.sha256(value).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    file = target / (digest + ".bin")
                    file.write_bytes(value)
                    selected.append(file)
                    if len(selected) >= limit:
                        break
                if len(selected) >= limit:
                    break
            if len(selected) >= limit:
                break
        pools[name] = selected
    print({k: len(v) for k, v in pools.items()})
    rng = random.Random(6971)
    orders = {}

    def choose(name: str) -> Path:
        if not orders.get(name):
            orders[name] = pools[name].copy()
            rng.shuffle(orders[name])
        return orders[name].pop()

    records = []
    for h, w in SHAPES:
        area = h * w
        count = 1024 if area <= 1048576 else 768 if area <= 2097152 else 512
        weights = (
            (10, 18, 60, 12)
            if area < 800000
            else (36, 24, 34, 6)
            if area < 1500000
            else (80, 18, 1, 1)
        )
        names = rng.choices(list(pools), weights, k=count)
        records.append(dict(h=h, w=w, files=[str(choose(n)) for n in names]))
    print(
        sum(len(r["files"]) for r in records),
        sum(len(r["files"]) * r["h"] * r["w"] * 2 for r in records) / 2**30,
    )
    write_json(CACHE / "plan.json", dict(records=records))


@torch.inference_mode()
def encode() -> None:
    import json
    from concurrent.futures import ThreadPoolExecutor

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    cv2.setNumThreads(1)
    flux = Flux2VAE(
        str(WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory), dtype=torch.bfloat16
    )
    ay = SteppeRGBAVAE(TEACHER).model.rgb
    records = json.loads((CACHE / "plan.json").read_text())["records"]
    with ThreadPoolExecutor(2) as pool:
        for idx in reversed(range(len(records))):
            row = records[idx]
            h, w = row["h"], row["w"]
            if (rank + idx) % 2:
                h, w = w, h
            files = row["files"][rank::8]
            dest = CACHE / f"{idx}_{rank}.npy"
            flag = CACHE / f"{idx}_{rank}_hff.npy"
            if flag.exists():
                continue
            output = np.lib.format.open_memmap(
                dest, "w+", np.float16, (len(files), 64, h // 8, w // 8)
            )
            features = np.empty(len(files), np.float32)
            size = max(1, min(6, 2097152 // (h * w)))
            futures = [
                pool.submit(render, p, h, w, idx * 10000 + i * 8 + rank)
                for i, p in enumerate(files)
            ]
            for start in range(0, len(files), size):
                image = np.stack([f.result() for f in futures[start : start + size]])
                pixels = torch.tensor(image, device="cuda").permute(0, 3, 1, 2).float() / 255
                codes = torch.cat(
                    [flux.encode(pixels)[:, :, 0], ay.encode(pixels)[:, :, 0]], 1
                ).half()
                assert torch.isfinite(codes).all()
                output[start : start + size] = codes.cpu().numpy()
                features[start : start + size] = estimate_immerkaer(pixels).flatten().cpu().numpy()
            output.flush()
            assert np.isfinite(features).all()
            np.save(flag, features)
            print(rank, idx, h, w, len(files), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="store_true")
    if parser.parse_args().stage:
        stage()
    else:
        encode()
