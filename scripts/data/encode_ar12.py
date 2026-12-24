"""Cache clean native means at full context for Taiga. Run the AR11 RGB preparation first."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import torch

from stdev.paths import BENCHMARK_DATA_DIRECTORY, TRAINING_DATA_DIRECTORY
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.minimax_h3_image_fast_encoder import BatchedTileH3Encoder
from stdev.vaes.minimax_h3_image_vae import MiniMaxH3ImageVAE
from stdev.weights import weight_path

AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_taiga"
CANONICAL = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae"
PHOTOS = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k"
TRAIN = TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k"


def prepare() -> None:
    """Share the exact AR11 targets. The latent cache is separate."""
    AXIS.mkdir(exist_ok=True, parents=True)
    for filename in ("manifest.json", "rgb.npy", "ground_truth", "low_resolution"):
        source = CANONICAL / filename
        target = AXIS / filename
        if not target.exists():
            target.symlink_to(source.relative_to(AXIS, walk_up=True))
        assert source.samefile(target)
    assert len(json.loads((AXIS / "manifest.json").read_text())["sample_names"]) == 1000


def validate() -> None:
    """Confirm row identity against the Axis exclusion audit and retain one copy per photo."""
    audit = json.loads((PHOTOS / "audit.json").read_text())
    manifest = json.loads((PHOTOS / "manifest.json").read_text())[:20000]
    flagged = set(audit["flagged"])
    identifiers = {}
    hashes = []
    with ThreadPoolExecutor(10) as pool:
        for index in range(32):
            count = min(629, 20000 - index * 629)
            targets = np.load(PHOTOS / f"{index:03d}.npy", mmap_mode="r")[:count]
            digest = hashlib.sha256(targets).hexdigest()
            for source, shape in (("flux", [32, 128, 128]), ("h3", [24, 64, 64])):
                path = TRAIN / f"{source}_{index:03d}.npy"
                record = json.loads(path.with_suffix(".json").read_text())
                codes = np.load(path, mmap_mode="r")
                if (
                    record["sha256"] != digest
                    or codes.shape != (count, *shape)
                    or codes.dtype != np.float16
                ):
                    raise ValueError(path)
            for row, value in enumerate(pool.map(hashlib.sha256, targets)):
                key = value.hexdigest()
                if manifest[len(hashes)] not in flagged:
                    identifiers.setdefault(key, [index, row])
                hashes.append(key)
    if (
        len(hashes) != 20000
        or hashlib.sha256("".join(hashes).encode()).hexdigest() != audit["digest"]
    ):
        raise ValueError("Training RGB no longer matches the Axis exclusion audit")
    if len(set(hashes)) != audit["unique"]:
        raise ValueError(audit)
    (TRAIN / "index.json").write_text(json.dumps(list(identifiers.values())))
    print(f"Verified 64 encoded shards, retained {len(identifiers)} distinct training photos")


class CacheEncoder(Protocol):
    """An encoder that provides full-frame posterior means for an image shard."""

    name: str
    axis: bool

    def __call__(self, pixels: torch.Tensor) -> torch.Tensor:
        """CUDA RGB [B,3,H,W] in [0,1] to FP32 CUDA means [B,C,h,w]."""
        ...


class Encoder:
    """The same released encoder is frozen for every decoder and every split."""

    def __init__(self, name: str, axis: bool = False) -> None:
        self.name = name
        self.axis = axis
        if name == "flux":
            self.model = Flux2VAE(str(weight_path("flux2_vae").parent), dtype=torch.bfloat16)
            self.model.requires_grad_(False)
        elif name == "h3":
            self.model = MiniMaxH3ImageVAE(str(weight_path("h3_vae").parent), dtype=torch.bfloat16)
            self.model.requires_grad_(False)
            if not axis:
                torch.backends.cudnn.allow_tf32 = False
                self.batched = BatchedTileH3Encoder(
                    self.model, use_bfloat16=False, compile_encoder=False, tiles_per_call=32
                )
        else:
            raise ValueError(name)
        del self.model.model.decoder
        self.model.eval()

    def __call__(self, pixels: torch.Tensor) -> torch.Tensor:
        """CUDA RGB [B,3,H,W] in [0,1] to FP32 normalized [B,32,H/8,W/8] or [B,24,H/16,W/16]."""
        if self.name == "flux" or self.axis:
            return self.model.encode(pixels)[:, :, 0]
        return self.batched.encode(pixels)


def images(batch: np.ndarray) -> torch.Tensor:
    """Byte RGB [B,H,W,3] to CUDA FP32 RGB [B,3,H,W] in [0,1]."""
    return torch.tensor(batch, device="cuda").permute(0, 3, 1, 2).float().div_(255)


def encode(encoder: CacheEncoder, source: Path, destination: Path, count: int) -> None:
    """Write an ordered cache shard atomically, including its input digest."""
    begin = time.monotonic()
    data = np.load(source, mmap_mode="r")[:count]
    if len(data) != count or data.dtype != np.uint8:
        raise ValueError(source)
    size = 4 if encoder.name in ("flux", "ay") or encoder.axis else 2
    path = destination.with_suffix(".tmp")
    for start in range(0, count, size):
        codes = encoder(images(data[start : start + size])).cpu().numpy()
        if start == 0:
            dtype = np.float32 if destination.parent == AXIS else np.float16
            array = np.lib.format.open_memmap(path, "w+", dtype, (count, *codes.shape[1:]))
        array[start : start + size] = codes
        if not np.isfinite(codes).all() or np.abs(codes).max() > 65504:
            raise ValueError(f"Invalid latent in {source} at {start}")
    array.flush()
    record = dict(
        source=source.name,
        sha256=hashlib.sha256(data).hexdigest(),
        outputs=list(array.shape),
        dtype=str(array.dtype),
        seconds=time.monotonic() - begin,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    destination.with_suffix(".json").write_text(json.dumps(record, indent=2))
    path.replace(destination)
    print(destination.name, record, flush=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["prepare", "validate", "h3", "flux"])
    parser.add_argument("--axis", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--shards", type=int, default=32)
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    name = arguments.source
    if name == "prepare":
        prepare()
        return
    if name == "validate":
        validate()
        return
    if arguments.axis:
        path = AXIS / "rgb.npy"
        encoder = Encoder(name, axis=True)
        encode(encoder, path, AXIS / f"{name}.npy", 1000)
        return
    TRAIN.mkdir(exist_ok=True, parents=True)
    encoder = Encoder(name)
    for index in range(arguments.rank, arguments.shards, arguments.world_size):
        path = PHOTOS / f"{index:03d}.npy"
        output = TRAIN / f"{name}_{index:03d}.npy"
        if not output.exists():
            encode(encoder, path, output, min(629, 20000 - 629 * index))


if __name__ == "__main__":
    main()
