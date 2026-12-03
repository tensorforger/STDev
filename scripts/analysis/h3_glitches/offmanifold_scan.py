"""
Per latent: off-manifold rms (generated - re-encoded official H3 decode) and translator sensitivity spots
(local chroma difference between translations of the generated and the re-encoded latent, same noise).
"""

import json
import sys

import torch
from common import (
    Path,
    chroma_glitch_map,
    decode,
    encode,
    load_latent,
    load_translator,
    load_vae,
    translate,
)

THRESHOLDS = (8.0, 12.0, 16.0)


def count_spots(error: torch.Tensor, threshold: float) -> int:
    masked = error.clone()
    count = 0
    while masked.max() > threshold:
        row, column = divmod(int(masked.argmax()), masked.shape[1])
        masked[max(0, row - 8) : row + 9, max(0, column - 8) : column + 9] = -1
        count += 1
    return count


def main() -> None:
    output_path = Path(sys.argv[1])
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae_small.safetensors")
    translator = load_translator("1step")
    results = {}
    for latent_path in map(Path, sys.argv[2:]):
        latents = load_latent(latent_path)
        reference = decode(h3_vae, latents)
        reencoded = encode(h3_vae, reference)
        translated = decode(flux_vae, translate(translator, latents, seed=4, hff=0.9))
        translated_clean = decode(flux_vae, translate(translator, reencoded, seed=4, hff=0.9))
        sensitivity = chroma_glitch_map(translated_clean, translated)
        megapixels = reference.shape[0] * reference.shape[1] / 1e6
        row, column = divmod(int(sensitivity.argmax()), sensitivity.shape[1])
        entry = {
            "megapixels": round(megapixels, 2),
            "off_manifold_rms": round(float((latents - reencoded).pow(2).mean().sqrt()), 4),
            "sensitivity_max": round(float(sensitivity.max()), 1),
            "max_at_token": [row // 4, column // 4],
            **{f"spots_over_{int(t)}_per_mp": round(count_spots(sensitivity, t) / megapixels, 2) for t in THRESHOLDS},
        }
        results[latent_path.stem.removesuffix("_00001_")] = entry
        print(latent_path.stem, json.dumps(entry), flush=True)
        torch.save(sensitivity, output_path.parent / f"sensitivity_{latent_path.stem}.pt")
    output_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
