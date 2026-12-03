"""Glitch spot probe: all H3 family decoders, both translations and a chroma amplified H3 decode around a token."""

import sys

import numpy as np
import torch
import torch.nn.functional as functional
from common import Path, decode, load_latent, load_vae, srgb_to_lab
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

OUTPUT_DIRECTORY = ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches"
RADIUS = 4


def lab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    epsilon, kappa = 216 / 24389, 24389 / 27
    inverse = lambda f: torch.where(f.pow(3) > epsilon, f.pow(3), (116 * f - 16) / kappa)
    xyz = torch.stack([inverse(fx), inverse(fy), inverse(fz)], dim=-1) * torch.tensor([0.95047, 1.0, 1.08883])
    matrix = torch.tensor([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    linear = (xyz @ matrix.T).clamp(0, 1)
    return torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear.pow(1 / 2.4) - 0.055)


def amplify_chroma(image: torch.Tensor, gain: float) -> torch.Tensor:
    lab = srgb_to_lab(image.clamp(0, 1))
    chroma = lab[..., 1:].permute(2, 0, 1)[None]
    local_mean = functional.avg_pool2d(chroma, 33, stride=1, padding=16, count_include_pad=False)
    lab[..., 1:] = (local_mean + gain * (chroma - local_mean))[0].permute(1, 2, 0)
    return lab_to_srgb(lab)


def main() -> None:
    saved_path, latent_path, row, column = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    data = torch.load(saved_path)
    latents = load_latent(latent_path)
    window = (
        slice((row - RADIUS) * 16, (row + RADIUS + 1) * 16),
        slice((column - RADIUS) * 16, (column + RADIUS + 1) * 16),
    )
    tiles = [data["reference"][window]]
    for vae_name in ("ostris_h3_image_vae_fp16.safetensors", "p-h3-image_vae_bf16.safetensors"):
        tiles.append(decode(load_vae(vae_name), latents)[window])
    tiles += [data["translated_generated"][window], data["translated_reencoded"][window]]
    tiles.append(amplify_chroma(data["reference"], 6.0)[window])
    tiles.append(amplify_chroma(data["translated_generated"], 6.0)[window])
    grid = torch.cat([torch.cat([tile, torch.ones(tile.shape[0], 3, 3)], dim=1) for tile in tiles], dim=1)
    picture = Image.fromarray((grid.clamp(0, 1).numpy() * 255).astype(np.uint8))
    picture.resize((picture.width * 2, picture.height * 2), Image.NEAREST).save(
        OUTPUT_DIRECTORY / f"probe_{latent_path.stem}_{row}_{column}.png"
    )
    print("order: h3, ostris, p-h3, translated(generated), translated(reencoded), h3 chroma x6, translated chroma x6")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
