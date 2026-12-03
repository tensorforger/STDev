"""
Posterior statistics on generated and real images: posterior std (normalized units) overall, in flat vs textured
tokens and at the labelled glitch spots; for generated latents the residual against the posterior mean of their own
H3 decode, standardized by the posterior std (z ~ N(0, 1) would mean the generator emits posterior samples).

usage: python posterior_stats.py
"""

import json

import numpy as np
import torch
import torch.nn.functional as functional
from common import Path, decode, load_latent
from PIL import Image
from posterior import H3Posterior

REAL_PHOTOS = [
    "human_014.jpg",
    "human_046.jpg",
    "human_073.jpg",
    "night&neon_051.jpg",
    "robotics_047.jpg",
    "vehicles_084.jpg",
]
INPUT_DIRECTORY = Path("/home/user/comfyui/input")


def load_photo(name: str, megapixels: float) -> torch.Tensor:
    image = Image.open(INPUT_DIRECTORY / name).convert("RGB")
    scale = (megapixels * 1e6 / (image.width * image.height)) ** 0.5
    size = (max(256, round(image.width * scale / 16) * 16), max(256, round(image.height * scale / 16) * 16))
    return torch.from_numpy(np.asarray(image.resize(size, Image.LANCZOS)) / 255.0).float()


def flatness(mean: torch.Tensor) -> torch.Tensor:
    """
    returns:
        detail: [h, w], token level high frequency energy of the posterior mean (latent minus 3x3 local mean)
    """
    latents = mean[:, :, 0]
    blurred = functional.avg_pool2d(functional.pad(latents, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return (latents - blurred)[0].norm(dim=0)


def describe(name: str, mean: torch.Tensor, std: torch.Tensor, spots: list | None = None) -> dict:
    token_std = std[0, :, 0].pow(2).mean(dim=0).sqrt()  # [h, w], rms over channels
    detail = flatness(mean)
    flat = detail <= detail.quantile(0.2)
    busy = detail >= detail.quantile(0.8)
    entry = {
        "rms_std": round(float(std.pow(2).mean().sqrt()), 4),
        "std_flat_tokens": round(float(token_std[flat].mean()), 4),
        "std_busy_tokens": round(float(token_std[busy].mean()), 4),
        "std_p99": round(float(token_std.quantile(0.99)), 4),
    }
    if spots:
        entry["std_at_spots"] = round(
            float(
                torch.stack(
                    [token_std[row - 1 : row + 2, column - 1 : column + 2].max() for row, column in spots]
                ).mean()
            ),
            4,
        )
    print(f"{name:34s} {json.dumps(entry)}", flush=True)
    return entry


def main() -> None:
    posterior = H3Posterior()
    labels = json.load(open("labels_dev.json")) + json.load(open("labels_heldout.json"))
    spots_by_latent: dict[str, list] = {}
    for label in labels:
        spots_by_latent.setdefault(label["latent"], []).append((label["row"], label["column"]))
    print("generated latents (posterior of their own H3 decode; residual = generated - posterior mean):")
    generated = sorted(spots_by_latent) + [
        "/home/user/comfyui/output/h3_failure/beauty_1024x1024_s404_00001_.latent",
        "/home/user/comfyui/output/h3_failure/fashion_1024x1024_s404_00001_.latent",
    ]
    for path in generated:
        latents = load_latent(Path(path))
        image = decode(posterior.vae, latents)
        mean, std = posterior.encode(image)
        entry = describe(Path(path).stem[:30], mean, std, spots_by_latent.get(path))
        residual = latents - mean
        z = residual / std
        print(
            f"   residual rms {float(residual.pow(2).mean().sqrt()):.3f}  rms std {entry['rms_std']:.4f}  standardized residual std {float(z.std()):.1f}",
            flush=True,
        )
    print("real photos (posterior at ~1 MP and ~4 MP):")
    for name in REAL_PHOTOS:
        for megapixels in (1.0, 4.0):
            mean, std = posterior.encode(load_photo(name, megapixels))
            describe(f"{name[:22]} {megapixels:.0f} MP", mean, std)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
