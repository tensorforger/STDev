"""Create standardized, frozen posterior-mean caches before the timed experiment."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import torch

from stdev.paths import MODELS_DIRECTORY, TRAINING_DATA_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    NUM_TRAIN,
    SAMPLES,
    TRAIN,
    VALIDATION,
    VIEWS,
    cache_file,
    encode,
    get_vae,
    pack,
    pixels,
    rgb,
)
from metrics import prepare_reference


def weights_digest(name: str) -> str:
    """Identify immutable VAE weights and calibration data for a particular latent cache."""
    digest = hashlib.sha256(name.encode())
    if name == "flux2":
        paths = [
            MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae" / "diffusion_pytorch_model.safetensors"
        ]
    elif name == "kvae":
        from stdev.vaes.kvae_image_3_0_vae import LATENTS_MEAN, LATENTS_STD

        digest.update(repr((LATENTS_MEAN, LATENTS_STD)).encode())
        root = MODELS_DIRECTORY / "KVAE-2D-3.0"
        paths = [root / "model.safetensors", root / "config.json"]
    elif name.startswith("late"):
        from continuation import checkpoint

        paths = [checkpoint(name)]
    elif name.startswith("initial"):
        paths = [
            MODELS_DIRECTORY / "FLUX.2-small-decoder" / "diffusion_pytorch_model.safetensors",
            TRAINING_DATA_DIRECTORY / "ar09_flux2_calibration" / "moments.pt",
        ]
    else:
        assert name.isdigit() and len(name) == 4
        paths = [research_run_directory("ar09_vae", f"run_{name}") / "checkpoints" / "model.pt"]
    for path in paths:
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


@torch.no_grad()
def prepare(name: str, model: torch.nn.Module | None = None) -> None:
    path = cache_file(name)
    weights = weights_digest(name)
    dataset = hashlib.sha256((TRAIN / "manifest.json").read_bytes()).hexdigest()
    if path.exists():
        stored = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if (
            stored["vae"] == name
            and stored["dataset_sha256"] == dataset
            and stored.get("weights_sha256") == weights
        ):
            print("Found cache", path, flush=True)
            return
        del stored
    path.parent.mkdir(parents=True, exist_ok=True)
    model = get_vae(name) if model is None else model
    batch = 64

    def codes(folder: Path) -> torch.Tensor:
        """All views of a split to float32 CUDA means [N,32,16,16]."""
        data = pixels(folder).reshape(-1, 128, 128, 3)
        return torch.cat(
            [
                encode(model, rgb(data[start : start + batch]))
                for start in range(0, len(data), batch)
            ]
        )

    started = time.monotonic()
    train = codes(TRAIN)
    assert len(train) == VIEWS * NUM_TRAIN and torch.isfinite(train).all()
    deviation, center = torch.std_mean(train, (0, 2, 3), keepdim=True)
    assert deviation.min() > 0
    tokens = pack((train - center) / deviation).bfloat16().cpu()
    del train
    valid = codes(VALIDATION)
    assert len(valid) == SAMPLES and torch.isfinite(valid).all()
    record = dict(
        vae=name,
        train=tokens,
        validation=valid.cpu(),
        center=center.cpu(),
        deviation=deviation.cpu(),
        dataset_sha256=dataset,
        weights_sha256=weights,
    )
    temporary = path.with_suffix(".tmp")
    torch.save(record, temporary)
    temporary.replace(path)
    print(
        name,
        len(tokens),
        "channel scales",
        float(deviation.min()),
        float(deviation.max()),
        "seconds",
        time.monotonic() - started,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference:
        prepare_reference()
    for name in args.models:
        prepare(name)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
