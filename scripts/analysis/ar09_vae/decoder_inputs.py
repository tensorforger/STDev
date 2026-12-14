"""Generate held-out codes and cache posterior parameters for a frozen-encoder robustness pilot."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

from stdev.paths import DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, STEPS, cache_file, unpack
from dit import DiT
from noise import model_for
from prepare import weights_digest
from subspace_pilot import BATCH, INPUTS, N_TEST

SAMPLES = 640
SCHEDULE = 512
SEED = 851
DESTINATION = DEV_DIRECTORY / "ar09_vae" / "decoder_pilot"


def source() -> tuple[torch.Tensor, str]:
    """Get first 2,048 training and last 192 diagnostic 128² RGB crops [N,3,128,128] on [-1,1]."""
    payload = torch.load(INPUTS, map_location="cpu", weights_only=True, mmap=True)
    pixels = payload["images"]
    keep = torch.cat([pixels[: BATCH * SCHEDULE], pixels[-N_TEST:]]).contiguous(
        memory_format=torch.channels_last
    )
    assert len(set(payload["indices"])) == len(pixels)
    return keep, hashlib.sha256(keep.numpy().tobytes()).hexdigest()


@torch.inference_mode()
def draws(name: str) -> tuple[torch.Tensor, str]:
    """Fresh class-balanced CPU DiT Euler samples [640,32,16,16] on the raw student scale."""
    folder = RESULTS / "quick" / name
    metrics = json.loads((folder / "metrics.json").read_text())
    data = torch.load(cache_file(name), map_location="cpu", weights_only=True, mmap=True)
    assert metrics["weights_sha256"] == data["weights_sha256"] == weights_digest(name)
    assert metrics["steps"] == 15136 and metrics["euler_steps"] == STEPS == 24
    assert metrics["seed"] == 910 and metrics["shift"] == 1.0 and metrics["ema"] == 0.999
    model = DiT().eval()
    checkpoint = folder / "05min.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    noise = torch.randn((SAMPLES, 64, 128), generator=torch.Generator().manual_seed(SEED))
    labels = torch.arange(SAMPLES) % 10
    latents = []
    for state, classes in zip(noise.split(32), labels.split(32), strict=True):
        for index in range(STEPS, 0, -1):
            sigma = torch.full((len(state),), index / STEPS)
            state = state - model(state, sigma, classes) / STEPS
        latents.append(unpack(state))
    codes = torch.cat(latents) * data["deviation"] + data["center"]
    assert codes.isfinite().all() and codes.shape == (SAMPLES, 32, 16, 16)
    return codes, digest


@torch.inference_mode()
def prepare(name: str) -> None:
    start = time.monotonic()
    assert not torch.cuda.is_available()
    images, fingerprint = source()
    model = model_for(name, "cpu")
    assert type(model).__name__ == "Pyramid"
    pairs = [model.posterior(batch) for batch in images.split(8)]
    means, logvars = [torch.cat(items) for items in zip(*pairs, strict=True)]
    assert means.shape == logvars.shape == (len(images), 32, 16, 16)
    scale = means[:-N_TEST].std((0, 2, 3), keepdim=True, correction=0)
    assert scale.min() > 0 and torch.isfinite(means).all() and torch.isfinite(logvars).all()
    print(
        name,
        "Encoded training and diagnostic crops",
        round(time.monotonic() - start, 1),
        flush=True,
    )
    generated, denoiser = draws(name)
    payload = dict(
        name=name,
        weights=weights_digest(name),
        images=fingerprint,
        means=means,
        logvars=logvars,
        scale=scale,
        generated=generated,
        seed=SEED,
        denoiser=denoiser,
    )
    DESTINATION.mkdir(parents=True, exist_ok=True)
    path = DESTINATION / f"{name}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    print(path, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    for model_name in parser.parse_args().models:
        prepare(model_name)
