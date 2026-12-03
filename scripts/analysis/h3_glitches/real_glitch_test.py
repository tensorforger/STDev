"""
Glitch search on real photos: each photo at ~1 MP and ~4 MP, H3 encoded as posterior mode (training-like) and as the
ComfyUI VAEEncode sample, translated by the 1-step student (hff 0.9, seed 4) and decoded with the FLUX.2 small decoder.
Top flat area chroma spots against the photo itself (ground truth); contact sheet per photo and scale:
photo | H3 decode | translation (mode) | translation (ComfyUI sample).

usage: python real_glitch_test.py OUTPUT_DIRECTORY [SPOTS]
"""

import json
import sys

import torch
from common import Path, decode, flat_area_glitch_map, load_translator, load_vae, translate
from evaluation import contact_sheet
from posterior import H3Posterior
from posterior_stats import REAL_PHOTOS, load_photo

TILE = 128


def top_spots(score: torch.Tensor, count: int) -> list[tuple[int, int, float]]:
    masked = score.clone()
    spots = []
    for _ in range(count):
        row, column = divmod(int(masked.argmax()), masked.shape[1])
        spots.append((row * 4, column * 4, float(masked[row, column])))
        masked[max(0, row - 12) : row + 13, max(0, column - 12) : column + 13] = -1
    return spots


def main() -> None:
    output_directory = Path(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    output_directory.mkdir(parents=True, exist_ok=True)
    posterior = H3Posterior()
    flux_vae = load_vae("flux2-vae_small.safetensors")
    translator = load_translator("1step")
    summary = {}
    for name in REAL_PHOTOS:
        for megapixels in (1.0, 4.0):
            photo = load_photo(name, megapixels)
            mean, std = posterior.encode(photo)
            sample = posterior.comfy_sample(mean, std)
            h3_decode = decode(posterior.vae, sample)
            translated = {
                kind: decode(flux_vae, translate(translator, latents, seed=4, hff=0.9))
                for kind, latents in (("mode", mean), ("sample", sample))
            }
            scores = {kind: flat_area_glitch_map(photo, image) for kind, image in translated.items()}
            spots = top_spots(torch.maximum(scores["mode"], scores["sample"]), count)
            rows = []
            for row, column, _ in spots:
                top = min(max(0, row - TILE // 2), photo.shape[0] - TILE)
                left = min(max(0, column - TILE // 2), photo.shape[1] - TILE)
                window = (slice(top, top + TILE), slice(left, left + TILE))
                rows.append(
                    [photo[window], h3_decode[window], translated["mode"][window], translated["sample"][window]]
                )
            tag = f"{Path(name).stem}_{int(megapixels)}mp"
            contact_sheet(rows, output_directory / f"{tag}.png")
            entry = {
                "size": list(photo.shape[:2]),
                "top_scores_mode": [
                    round(float(value), 2) for value in scores["mode"].flatten().topk(400).values[::100]
                ],
                "top_scores_sample": [
                    round(float(value), 2) for value in scores["sample"].flatten().topk(400).values[::100]
                ],
                "mode_vs_sample_psnr": round(
                    float(-10 * torch.log10((translated["mode"] - translated["sample"]).pow(2).mean())), 1
                ),
                "spots_h3_tokens": [(row // 16, column // 16) for row, column, _ in spots],
            }
            summary[tag] = entry
            print(tag, json.dumps(entry), flush=True)
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
