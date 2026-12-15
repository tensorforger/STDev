"""Cache the RGB codes of the Axis roundtrip roster on the full Imagenette splits."""

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from stdev.paths import BENCHMARK_CACHE_DIRECTORY, SOURCES_DIRECTORY
from stdev.vaes.vae import VAE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_roundtrip import VAES

SOURCE = SOURCES_DIRECTORY / "imagenette2-320"
CACHE = BENCHMARK_CACHE_DIRECTORY / "imagenette2_320_vae_rgb_256"
SPLITS = {"train": 9469, "val": 3925}
SIDE = 256
BATCH = 32


def resize(path: Path) -> np.ndarray:
    """Return one full-frame RGB image with antialiased downsampling."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Unreadable image {path}")
    resized = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def prepare() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Map splits to CPU RGB bytes [N,H,W,3] and int64 class IDs [N] in filename order."""
    classes = sorted(path.name for path in (SOURCE / "train").iterdir() if path.is_dir())
    if len(classes) != 10:
        raise ValueError(classes)
    manifest = dict(
        classes=classes, source=SOURCE.name, side=SIDE, resize="OpenCV INTER_AREA", splits={}
    )
    batches = {}
    cv2.setNumThreads(1)
    for split, count in SPLITS.items():
        paths = sorted((SOURCE / split).glob("*/*.JPEG"))
        labels = [classes.index(path.parent.name) for path in paths]
        if len(paths) != count or len(set(labels)) != 10:
            raise ValueError(f"Unexpected {split} split ({len(paths)} images)")
        with ThreadPoolExecutor(12) as workers:
            images = np.stack(list(workers.map(resize, paths)))
        manifest["splits"][split] = dict(
            paths=[str(path.relative_to(SOURCE)) for path in paths],
            labels=labels,
            rgb_sha256=hashlib.sha256(images).hexdigest(),
        )
        batches[split] = torch.from_numpy(images), torch.tensor(labels)
    destination = CACHE / "manifest.json"
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise ValueError(f"Dataset changed. Move the previous cache before rebuilding {CACHE}")
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(destination)
    return batches


def encode_rgb(name: str, vae: VAE, pixels: torch.Tensor) -> torch.Tensor:
    """RGB FP32 [B,3,H,W] in [0,1] to normalized FP32 means [B,C,h,w]."""
    if name.startswith("steppe_"):
        bundle = vae.rgba
        model = bundle.model
        raw = model.rgb.encode(pixels) if bundle.preset == "teacher" else model.encode_rgb(pixels)
        codes = (raw - bundle.center[:, :32]) / bundle.scale[:, :32]
    else:
        codes = vae.encode(pixels)
    return codes.squeeze(2)


@torch.inference_mode()
def cache_encoder(
    name: str, batches: dict[str, tuple[torch.Tensor, torch.Tensor]], cache: Path = CACHE
) -> None:
    """Store complete splits atomically from CPU RGB [N,H,W,3] bytes and int64 class IDs [N]."""
    start = time.monotonic()
    vae = VAES[name].load().eval()
    directory = cache / name
    directory.mkdir(exist_ok=True)
    for split, (images, labels) in batches.items():
        destination = directory / f"{split}.safetensors"
        if destination.exists():
            with safe_open(destination, framework="pt") as data:
                if data.get_slice("latents").get_shape()[0] != len(images) or not torch.equal(
                    data.get_tensor("labels"), labels
                ):
                    raise ValueError(f"Invalid cache {destination}")
            continue
        chunks = []
        for batch in images.split(BATCH):
            pixels = batch.cuda().permute(0, 3, 1, 2).contiguous().float().div_(255)
            chunks.append(encode_rgb(name, vae, pixels).cpu())
        latents = torch.cat(chunks).contiguous()
        if latents.ndim != 4 or len(latents) != len(labels) or not latents.isfinite().all():
            raise ValueError(f"Invalid latents for {name} {split}")
        temporary = destination.with_suffix(".tmp")
        save_file(
            {"latents": latents, "labels": labels},
            temporary,
            metadata={"vae": name, "split": split},
        )
        temporary.replace(destination)
        print(
            name, split, list(latents.shape), f"{time.monotonic() - start:.1f}s elapsed", flush=True
        )


def main() -> None:
    torch.set_num_threads(6)
    CACHE.mkdir(parents=True, exist_ok=True)
    batches = prepare()
    for name in VAES:
        cache_encoder(name, batches)


if __name__ == "__main__":
    main()
