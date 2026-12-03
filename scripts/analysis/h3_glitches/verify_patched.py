"""
Node-identical check of patched translator files: whole latent, bf16, production `steppe` loader and translate path;
renders the given H3 token spots (H3 decode | original | patched files) and prints the whole image PSNR between the
original and each patched translation.

usage: python verify_patched.py LATENT OUTPUT_PNG ROW,COLUMN[;ROW,COLUMN...] PATCHED_FILE [PATCHED_FILE ...]
"""

import sys

import torch
from common import Path, decode, load_latent, load_vae
from evaluation import contact_sheet
from steppe.translation import TranslateSettings, load_translator_file

ORIGINAL = "/home/user/ML/Steppe-H3-to-Flux.2/steppe_h3_to_flux_2_200M_1step.safetensors"
RADIUS = 4


def translate_file(path: str, latents: torch.Tensor, vae) -> torch.Tensor:
    translator = load_translator_file(path, torch.bfloat16)
    translator.model.to("cuda")
    image = decode(vae, translator.translate(latents, TranslateSettings(hff=0.9, seed=4), "cuda"))
    translator.model.to("cpu")
    return image


if __name__ == "__main__":
    latent_path, output_path, spots_text, patched = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
    spots = [tuple(int(value) for value in spot.split(",")) for spot in spots_text.split(";")]
    with torch.inference_mode():
        latents = load_latent(latent_path)
        flux_vae = load_vae("flux2-vae_small.safetensors")
        reference = decode(load_vae("minimax_h3_image_vae_fp16.safetensors"), latents)
        images = [reference, translate_file(ORIGINAL, latents, flux_vae)] + [
            translate_file(path, latents, flux_vae) for path in patched
        ]
        for path, image in zip(patched, images[2:]):
            psnr = float(-10 * torch.log10((image - images[1]).pow(2).mean()))
            print(f"{Path(path).name}: whole image PSNR vs original translation {psnr:.1f} dB")
        rows = []
        for row, column in spots:
            window = (
                slice((row - RADIUS) * 16, (row + RADIUS + 1) * 16),
                slice((column - RADIUS) * 16, (column + RADIUS + 1) * 16),
            )
            rows.append([image[window] for image in images])
        contact_sheet(rows, output_path)
