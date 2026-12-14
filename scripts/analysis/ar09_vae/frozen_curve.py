"""Evaluate the frozen-encoder WiT decoder trajectory on held-out 4KLSDB RGB and true codes."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    research_run_directory,
)

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
import frequency
from common import write_json
from noise import model_for
from prepare import weights_digest
from seams import gradient_profile, phase_profile, summarize

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "frozen_decoders"
TEMPORARY = DEV_DIRECTORY / "ar09_vae" / "frozen_decoders"
IMAGES = DEV_DIRECTORY / "ar09_vae" / "images" / "frozen-decoders"
PAIRS = {"kvae": ("0140", "0142"), "0133": ("0141", "0143")}
PARENT = {child: source for source, children in PAIRS.items() for child in children}
NAMES = ("0140", "0141", "0142", "0143")
ROWS = np.linspace(8192, 49690, 24).round().astype(int).tolist()
assert not set(ROWS) & {24680, 26573, 28922, 33187, 34421, 42983, 49510}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def payload(image: torch.Tensor) -> str:
    """SHA256 of a CPU tensor of RGB bytes or float32 codes of any shape."""
    return hashlib.sha256(image.contiguous().numpy()).hexdigest()


def photos() -> torch.Tensor:
    """Load [24,1024,1024,3] uint8 RGB bytes from distinct photos outside decoder training."""
    root = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
    names = json.loads((root / "manifest.json").read_text())
    assert len({names[i] for i in ROWS}) == len(ROWS)
    assert not {names[i] for i in ROWS} & set(names[:8192])
    shards = [np.load(path, mmap_mode="r") for path in sorted(root.glob("*.npy"))]
    ends = np.cumsum([len(x) for x in shards])
    arrays = []
    for row in ROWS:
        shard = int(ends.searchsorted(row, side="right"))
        arrays.append(shards[shard][row - (ends[shard - 1] if shard else 0)])
    return torch.from_numpy(np.stack(arrays))


def checkpoint(name: str, minute: int) -> Path:
    return (
        research_run_directory("ar09_vae", "run_" + name)
        / "checkpoints"
        / ("model.pt" if minute == 30 else f"decoder_{minute:02d}.pt")
    )


def verify(name: str) -> dict:
    """Require the final encoder to equal the source parameter for parameter before replay."""
    parent = PARENT[name]
    source = model_for(parent, "cpu")
    encoder = source.model.encoder if parent == "kvae" else source.encoder
    data = torch.load(checkpoint(name, 30), weights_only=True, map_location="cpu", mmap=True)
    state = {k.removeprefix("encoder."): v for k, v in data.items() if k.startswith("encoder.")}
    assert state.keys() == encoder.state_dict().keys()
    for key, value in encoder.state_dict().items():
        assert value.dtype == state[key].dtype and torch.equal(value, state[key]), (
            key,
            value.shape,
        )
    return dict(
        name=name,
        parent=parent,
        weights=weights_digest(name),
        source=weights_digest(parent),
        tensors=len(state),
    )


def decoder(name: str, minute: int) -> torch.nn.Module:
    if name in PAIRS:
        assert minute == 0
        source = model_for(name, "cpu")
        return (source.model if name == "kvae" else source).decoder.eval()
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    model = run.build().decoder
    state = torch.load(checkpoint(name, minute), map_location="cpu", weights_only=True, mmap=True)
    if minute == 30:
        state = {
            k.removeprefix("decoder."): v for k, v in state.items() if k.startswith("decoder.")
        }
    model.load_state_dict(state, strict=True)
    return model.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def prepare(name: str) -> None:
    pixels = photos()
    model = model_for(name, "cpu")
    source = model.model if name == "kvae" else model
    latents = []
    for image in pixels.split(1):
        rgb = image.permute(0, 3, 1, 2).float() / 255
        latents.append(source.encoder(rgb * 2 - 1).chunk(2, dim=1)[0].contiguous())
    codes = torch.cat(latents)
    assert codes.shape == (len(ROWS), 32, 128, 128) and codes.isfinite().all()
    TEMPORARY.mkdir(exist_ok=True, parents=True)
    torch.save(
        dict(rows=ROWS, weights=weights_digest(name), rgb=payload(pixels), codes=codes),
        TEMPORARY / f"{name}.pt",
    )
    print(name, codes.std().item(), flush=True)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute PSNR in dB for one pair of [1,3,1024,1024] RGB images in [0,1]."""
    return float(-10 * (a - b).square().mean().clamp_min(1e-12).log10())


@torch.inference_mode()
def evaluate(name: str, minute: int) -> dict:
    parent = PARENT.get(name, name)
    cache = torch.load(TEMPORARY / f"{parent}.pt", weights_only=True, map_location="cpu", mmap=True)
    assert cache["weights"] == weights_digest(parent) and cache["rows"] == ROWS
    images = photos()
    assert cache["rgb"] == payload(images)
    latents = cache["codes"]
    noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(7746))
    perturbed = latents + noise * latents.std((0, 2, 3), keepdim=True) * 0.1
    model = decoder(name, minute)
    powers, gradients, phases, quality, sensitivity = [], [], [], [], []
    for raw, altered, image in zip(
        latents.split(1), perturbed.split(1), images.split(1), strict=True
    ):
        truth = image.permute(0, 3, 1, 2).float() / 255
        clean = ((model(raw.contiguous(memory_format=torch.channels_last)) + 1) * 0.5).clamp(0, 1)
        noisy = ((model(altered.contiguous(memory_format=torch.channels_last)) + 1) * 0.5).clamp(
            0, 1
        )
        delta = noisy - clean
        gradients.append(gradient_profile(delta, 8))
        phases.append(phase_profile(delta, 8))
        powers.append(frequency.statistics(clean, truth))
        sensitivity.append(psnr(clean, noisy))
        quality.append(psnr(clean.mul(255).round().div(255), truth))
    bands = frequency.ratios(torch.cat(powers).sum(0).numpy())
    profile = summarize(torch.cat(gradients), torch.cat(phases))
    result = dict(
        name=name,
        parent=parent,
        minute=minute,
        rows=ROWS,
        rgb=cache["rgb"],
        codes=payload(latents),
        noise=payload(noise),
        psnr=float(np.mean(quality)),
        noise_psnr=float(np.mean(sensitivity)),
        power=float(bands[3, 0]),
        correlation=float(bands[3, 4]),
        boundary=profile["ratio"],
        spread=profile["max_min"],
        per_photo=quality,
        noise_by_photo=sensitivity,
    )
    write_json(ROOT / "curves" / f"{name}_{minute}.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*PAIRS, *NAMES))
    parser.add_argument("--minute", type=int, choices=(0, 10, 20, 30), default=0)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    start = time.monotonic()
    if args.prepare:
        prepare(args.name)
    if args.minute == 30:
        print(verify(args.name))
    record = evaluate(args.name, args.minute)
    print(
        args.name,
        args.minute,
        *(
            round(record[key], 4)
            for key in ("psnr", "power", "correlation", "noise_psnr", "boundary", "spread")
        ),
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    main()
