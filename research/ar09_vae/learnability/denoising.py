"""Decode real one-step DiT estimation errors and matched controls on held-out images."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from common import (
    RESULTS,
    SEED,
    VAE_NAMES,
    VALIDATION,
    cache_file,
    labels,
    pack,
    pixels,
    unpack,
    write_json,
)
from dit import DiT
from edge_response import measure
from noise import decode, encode, model_for
from prepare import weights_digest
from seams import gradient_profile, phase_profile, summarize
from train import balanced_indices

ERROR_SEED = 521
INDEX_SEED = 207
CONDITIONS = ("estimate", "shuffle", "gaussian")


def rms(errors: torch.Tensor) -> torch.Tensor:
    """[B,C,H,W] standardized errors to [B,1,1,1] RMS levels per example."""
    return errors.square().mean((1, 2, 3), keepdim=True).sqrt()


def controls(errors: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pair [B,32,16,16] DiT errors with a cell permutation and equal-RMS spherical noise."""
    generator = torch.Generator().manual_seed(ERROR_SEED + 1)
    count = len(errors)
    order = torch.rand((count, 256), generator=generator).argsort(1)
    assert torch.equal(order.sort(1).values, torch.arange(256).expand(count, -1))
    shuffled = errors.flatten(2).gather(2, order[:, None, :].expand(-1, 32, -1)).reshape_as(errors)
    normal = torch.randn(errors.shape, generator=generator)
    normal = normal * rms(errors) / rms(normal)
    torch.testing.assert_close(rms(shuffled), rms(errors))
    torch.testing.assert_close(rms(normal), rms(errors))
    torch.testing.assert_close(shuffled.mean((2, 3)), errors.mean((2, 3)))
    return dict(estimate=errors, shuffle=shuffled, gaussian=normal)


def diagnostics(
    source: torch.Tensor, clean: torch.Tensor, changed: torch.Tensor, residual: torch.Tensor
) -> dict:
    """Three RGB batches [B,3,128,128] in [0,1] and [B,32,16,16] standardized errors."""
    region = [
        measure(*[x.permute(1, 2, 0).numpy() * 255 for x in row])
        for row in zip(source, clean, changed, strict=True)
    ]
    error = changed - clean
    scores = summarize(gradient_profile(error, 8), phase_profile(error, 8))
    adjacent = (residual[:, :, 1:] * residual[:, :, :-1]).mean((1, 2, 3))
    adjacent += (residual[:, :, :, 1:] * residual[:, :, :, :-1]).mean((1, 2, 3))
    power = rms(residual).flatten()
    adjacent = adjacent / (2 * power.square()).clamp_min(1e-12)
    return dict(
        per_image=region,
        average={key: float(np.mean([row[key] for row in region])) for key in region[0]},
        latent_rms=float(power.mean()),
        latent_adjacent=float(adjacent.mean()),
        seam=scores,
    )


@torch.inference_mode()
def run(
    name: str, minute: int, count: int, levels: list[float], smoke: bool, quick: bool = False
) -> None:
    assert not torch.cuda.is_available()
    images = labels(VALIDATION)
    index = balanced_indices(images, count, INDEX_SEED)
    classes = images[index]
    assert classes.bincount().tolist() == [count] * 10
    source = (
        torch.from_numpy(pixels(VALIDATION)[0, index.numpy()].copy()).permute(0, 3, 1, 2).float()
        / 255
    )
    data = torch.load(cache_file(name), map_location="cpu", weights_only=True, mmap=True)
    assert data["vae"] == name and data["weights_sha256"] == weights_digest(name)
    center = data["center"]
    scale = data["deviation"]
    assert center.shape == scale.shape == (1, 32, 1, 1) and scale.min() > 0
    vae = model_for(name, "cpu")
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in vae.parameters())
    means = torch.cat([encode(vae, batch) for batch in source.split(8)])
    codes = (means - center) / scale
    generator = torch.Generator().manual_seed(ERROR_SEED)
    noise = torch.randn(codes.shape, generator=generator)
    torch.testing.assert_close(unpack(pack(codes)), codes, rtol=0, atol=0)
    folder = (RESULTS / "quick" if quick else RESULTS) / name
    if quick:
        metrics = json.loads((folder / "metrics.json").read_text())
        assert minute == 5 and not metrics["smoke"] and metrics["steps"] == 15136
        assert metrics["seed"] == SEED and metrics["weights_sha256"] == data["weights_sha256"]
        assert metrics["dataset_sha256"] == data["dataset_sha256"]
    checkpoint = folder / f"{minute:02d}min.pt"
    denoiser = DiT().eval()
    denoiser.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    with checkpoint.open("rb") as file:
        weights = hashlib.file_digest(file, "sha256").hexdigest()

    def render(latent: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,16,16] posterior means to clipped [B,3,128,128] RGB in [0,1]."""
        value = torch.cat([decode(vae, batch) for batch in latent.split(8)])
        assert value.isfinite().all() and value.shape == source.shape
        return value

    clean = render(means)
    destination = folder / ("denoise_smoke" if smoke else "denoise")
    destination.mkdir(parents=True, exist_ok=True)
    result = dict(
        name=name,
        seed=SEED,
        minute=minute,
        examples=index.tolist(),
        noise_seed=ERROR_SEED,
        vae_sha256=data["weights_sha256"],
        dataset_sha256=data["dataset_sha256"],
        dit_sha256=weights,
        levels={},
    )
    selections = torch.arange(10) * count
    preview = dict(source=source[selections], clean=clean[selections])
    for level in levels:
        assert 0 < level < 1
        sigma = torch.full((len(source),), level, dtype=torch.float32)
        state = codes.lerp(noise, level)
        velocity = unpack(denoiser(pack(state), sigma, classes))
        predicted = state - level * velocity
        residual = predicted - codes
        torch.testing.assert_close(
            residual, level * (noise - codes - velocity), atol=2e-6, rtol=2e-5
        )
        losses = {}
        for tag, delta in controls(residual).items():
            changed = render(means + scale * delta)
            scores = diagnostics(source, clean, changed, delta)
            losses[tag] = scores
            preview[f"{level}_{tag}"] = changed[selections]
            print(
                name,
                minute,
                level,
                tag,
                *(
                    round(x, 4)
                    for x in [
                        scores["latent_rms"],
                        scores["latent_adjacent"],
                        *[
                            scores["average"][k]
                            for k in ("rms", "flat", "edge", "fraction", "incremental_edge_r2")
                        ],
                        scores["seam"]["ratio"],
                    ]
                ),
                flush=True,
            )
        result["levels"][str(level)] = losses
    write_json(destination / f"{minute:02d}min.json", result)
    torch.save(preview, destination / f"{minute:02d}min.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--minute", choices=(5, 30), type=int, default=30)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.quick:
        if args.name not in ("flux2", "kvae") and not (len(args.name) == 4 and args.name.isdigit()):
            parser.error("Select flux2, kvae or a four-digit AR09 run.")
        args.minute = 5
    elif args.name not in VAE_NAMES:
        parser.error("Select a model in the matched DiT comparison.")
    cv2.setNumThreads(1)
    run(
        args.name,
        args.minute,
        1 if args.smoke else 10,
        [0.10] if args.smoke else [0.10, 0.25],
        args.smoke,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
