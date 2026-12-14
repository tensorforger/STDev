"""Audit reuse of the frozen RGB model with an independent, arbitrarily perturbed opacity branch."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "opaque_prefix"
sys.path.insert(0, str(PHASE))
from benchmark import ColorOnly


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def exact(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Check all values including layout-independent equality of the [N,C,...] tensors."""
    assert first.dtype == second.dtype and first.shape == second.shape
    assert torch.isfinite(first).all() and torch.equal(first, second)
    return True


@torch.inference_mode()
def measure(names: list[str], device: str, all_generated: bool) -> None:
    root = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability" / "photo" / "910"
    folder = root / ("full" if all_generated else "0028")
    prediction = folder / "predictions.pt"
    generated = torch.load(prediction, weights_only=True, map_location="cpu", mmap=True)["latents"][
        :, :32
    ]
    assert generated.shape == (3925, 32, 16, 16)
    if not all_generated:
        generated = generated[:8]
    colors = np.load(BENCHMARK_DATA_DIRECTORY / "ar09_imagenette_128" / "rgb.npy", mmap_mode="c")
    inputs = torch.from_numpy(colors.reshape(-1, 128, 128, 3)[:8]).permute(0, 3, 1, 2).float() / 255
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    reference = ColorOnly(True).eval().to(memory_format=torch.channels_last)
    original = {key: value.clone() for key, value in reference.rgb.state_dict().items()}
    reference.to(device=device, dtype=dtype)
    rgb = inputs.to(device)
    x = torch.cat((rgb, torch.ones_like(rgb[:, :1])), 1)
    signed = (x * 2 - 1).to(dtype).contiguous(memory_format=torch.channels_last)
    mean, variance = reference.posterior(signed)
    encoded = reference.encode(x)
    expected = reference.decode(encoded)[:, :3]
    assert torch.equal(mean, encoded[:, :, 0])
    draws = torch.Generator(device=device).manual_seed(88712)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in names:
        assert re.fullmatch(r"[0-9]{4}", name)
        run = load_run(PHASE / "runs" / f"run_{name}.py")
        model = run.load(device="cpu", dtype=torch.float32)
        assert model.separate and model.latent_channels > 32
        assert original.keys() == model.rgb.state_dict().keys()
        for key, value in model.rgb.state_dict().items():
            exact(original[key], value)
        model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
        z, v = model.posterior(signed)
        exact(mean, z[:, :32])
        exact(variance, v[:, :32])
        variant = signed.clone()
        variant[:, 3:].uniform_(-1.0, 1.0, generator=draws)
        alt, log = model.posterior(variant)
        exact(mean, alt[:, :32])
        exact(variance, log[:, :32])
        exact(expected, model.decode(z.unsqueeze(2))[:, :3])
        random = model.latent_channels - 32
        for codes in generated.split(64):
            latent = codes.to(device).contiguous(memory_format=torch.channels_last)
            side = torch.randn((len(codes), random, 16, 16), generator=draws, device=device)
            value = reference.decode(latent.unsqueeze(2))[:, :3]
            altered = model.decode(torch.cat((latent, side), 1).unsqueeze(2))
            exact(value, altered[:, :3])
        record = dict(
            name=name,
            weights=digest(run.directory() / "checkpoints" / "model.pt"),
            dtype=str(dtype),
            training_weights=len(original),
            parameters=sum(t.numel() for t in original.values()),
            alpha_channels=random,
            source=folder.name,
            predictions=digest(prediction),
            rgb_cases=len(inputs),
            generated=len(generated),
            mean_equal=True,
            logvar_equal=True,
            color_equal=True,
        )
        target = OUT / (name + "-" + device + ("-full" if all_generated else "") + ".json")
        target.write_text(json.dumps(record, indent=2))
        print(
            name,
            record["training_weights"],
            record["parameters"],
            record["alpha_channels"],
            "identical RGB on",
            record["rgb_cases"],
            "input pairs and",
            record["generated"],
            "generated predictions",
            flush=True,
        )
        del model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--all-generated", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8 if args.device == "cpu" else 4)
    measure(args.names, args.device, args.all_generated)


if __name__ == "__main__":
    main()
