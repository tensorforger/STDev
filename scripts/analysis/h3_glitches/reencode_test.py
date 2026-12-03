"""Generated latent vs the re-encoded official H3 decode of it: does the translator glitch follow the off-manifold part?"""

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

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

OUTPUT_DIRECTORY = ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches"


def top_spots(error: torch.Tensor, count: int) -> list:
    masked = error.clone()
    spots = []
    for _ in range(count):
        row, column = divmod(int(masked.argmax()), masked.shape[1])
        spots.append((row * 4 // 16, column * 4 // 16, round(float(masked[row, column]), 1)))
        masked[max(0, row - 16) : row + 17, max(0, column - 16) : column + 17] = -1
    return spots


def main() -> None:
    latent_path = Path(sys.argv[1])
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae_small.safetensors")
    translator = load_translator("1step")
    latents = load_latent(latent_path)
    reference = decode(h3_vae, latents)
    reencoded = encode(h3_vae, reference)
    detail = (latents - reencoded)[0, :, 0]
    print(f"off-manifold part: rms {detail.pow(2).mean().sqrt():.3f} vs latent rms {latents.pow(2).mean().sqrt():.3f}")
    outputs = {}
    for name, source in (("generated", latents), ("reencoded", reencoded)):
        outputs[name] = decode(flux_vae, translate(translator, source, seed=4, hff=0.9))
        error = chroma_glitch_map(reference, outputs[name])
        print(
            f"{name}: chroma p99.99 {error.flatten().quantile(0.9999):.1f} max {error.max():.1f} top spots (H3 token, value) {top_spots(error, 5)}"
        )
    torch.save(
        {
            "reference": reference,
            **{f"translated_{key}": value for key, value in outputs.items()},
            "reencoded_latents": reencoded,
        },
        OUTPUT_DIRECTORY / f"reencode_{latent_path.stem}.pt",
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
