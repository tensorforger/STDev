"""
Periodic structure of H3 latents from the encoder's 256 px tiling: profile of the token level high frequency energy
along columns / rows, its autocorrelation and power at the tile stride (12 tokens = 192 px at 1024), and the energy at
the actual seam positions of ComfyUI's split_tiles layout for that size, for encoded photos and generated latents.

usage: python tile_structure.py
"""

import math

import torch
import torch.nn.functional as functional
from common import Path, load_latent
from posterior import H3Posterior
from posterior_stats import load_photo

TILE = 256
OVERLAP = 64
RATIO = 16


def split_tiles(length: int) -> list[int]:
    """ComfyUI MiniMaxH3VideoVAE.split_tiles: tile start positions (px) for an image side."""
    if TILE >= length:
        return [0]
    count = math.ceil(length / TILE)
    while True:
        overlaps = [OVERLAP] * (count - 1)
        remaining = TILE * count - sum(overlaps) - length
        if remaining < 0:
            count += 1
        else:
            break
    for index in range(remaining // RATIO):
        overlaps[index % (count - 1)] += RATIO
    starts = [0]
    for index in range(count - 1):
        starts.append(starts[-1] + TILE - overlaps[index])
    return starts


def seam_tokens(length_px: int) -> list[int]:
    """Latent token indices where a new tile starts (blend regions begin)."""
    return [start // RATIO for start in split_tiles(length_px)[1:]]


def detail_energy(latents: torch.Tensor) -> torch.Tensor:
    """
    returns:
        energy: [h, w], token level high frequency energy (latent minus 3x3 local mean)
    """
    image = latents[:, :, 0] if latents.ndim == 5 else latents
    blurred = functional.avg_pool2d(functional.pad(image, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return (image - blurred)[0].pow(2).sum(0)


def jump_profile(latents: torch.Tensor, axis: int) -> torch.Tensor:
    """
    returns:
        profile: [n - 1], mean squared difference between neighbouring token columns (axis -1) or rows (axis -2),
        normalized by its median (seams show up as peaks)
    """
    image = latents[:, :, 0] if latents.ndim == 5 else latents
    difference = image.diff(dim=axis).pow(2).sum(1)[0]  # [h, w - 1] or [h - 1, w]
    profile = difference.mean(dim=0 if axis == -1 else 1)
    return profile / profile.median()


def describe(name: str, latents: torch.Tensor, width_px: int, height_px: int) -> None:
    for axis, length_px, label in ((-1, width_px, "columns"), (-2, height_px, "rows")):
        profile = jump_profile(latents, axis)
        seams = [token for token in seam_tokens(length_px) if token - 1 < len(profile)]
        seam_values = []
        for seam in seams:
            seam_values += [float(profile[max(0, seam - 1)]), float(profile[min(len(profile) - 1, seam + 3)])]
        periodic = profile[: len(profile) // 12 * 12].view(-1, 12).mean(0)
        print(
            f"{name:34s} {label:7s} n={len(profile) + 1:3d} jump at 1024-layout phase (mod 12) max/median {float(periodic.max() / periodic.median()):.3f} "
            f"argmax {int(periodic.argmax())}; at this size's seam starts/ends {sum(seam_values) / max(1, len(seam_values)):.3f} (profile median 1)"
        )


def main() -> None:
    posterior = H3Posterior()
    for name in ("human_014.jpg", "vehicles_084.jpg"):
        for megapixels in (1.0, 4.0):
            image = load_photo(name, megapixels)
            mean, _ = posterior.encode(image)
            describe(f"encoded {name[:12]} {image.shape[1]}x{image.shape[0]}", mean, image.shape[1], image.shape[0])
    for path in (
        "/home/user/comfyui/output/h3_failure/fashion_1024x1024_s404_00001_.latent",
        "/home/user/comfyui/output/h3_failure/beauty_1024x1024_s404_00001_.latent",
        "/home/user/comfyui/output/h3_glitch/long_2048x2048_s11_00001_.latent",
        "/home/user/comfyui/output/h3_glitch/long_1664x2496_s11_00001_.latent",
        "/home/user/comfyui/output/h3_user/u261_00001_.latent",
    ):
        latents = load_latent(Path(path))
        height, width = latents.shape[-2:]
        describe(f"generated {Path(path).stem[:22]} {width * 16}x{height * 16}", latents, width * 16, height * 16)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
