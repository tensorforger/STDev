"""
Weight editing harness for the H3 -> FLUX.2 single step student: differentiable forward on window aligned crops
(noise cropped from the full size draw of the ComfyUI node, so crop outputs match full image outputs away from the
crop border) and the failure set (spot cases with H3 decode and FLUX.2 encoded references).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from common import TRANSLATOR_DIRECTORY, decode, encode, load_latent, load_vae
from steppe.latent_spaces import FLUX_2
from steppe.translation import load_translator_file, pad_to_window_grid

CROP_TOKENS = 32
NOISE_SEED = 4
HFF = 0.9


@dataclass
class SpotCase:
    """
    One labelled glitch (or clean control) spot on a CROP_TOKENS x CROP_TOKENS H3 token crop.

    source: [1, 24, 32, 32], H3 latents (ComfyUI layout == model space)
    noise: [1, 32, 64, 64], unit gaussian crop of the full size node noise (seed NOISE_SEED)
    target: [1, 32, 64, 64], FLUX.2 model space latents of the official H3 decode of the crop region
    reference: [512, 512, 3], official H3 decode, RGB [0...1]
    spot: (row, column) of the glitch centre in H3 tokens inside the crop
    """

    name: str
    source: torch.Tensor
    noise: torch.Tensor
    target: torch.Tensor
    reference: torch.Tensor
    spot: tuple[int, int]
    glitch: bool


def load_cases(path: str | Path) -> list[SpotCase]:
    import sys

    sys.modules["__main__"].SpotCase = SpotCase
    return torch.load(path, weights_only=False)


def load_student(dtype: torch.dtype = torch.float32, kind: str = "1step"):
    translator = load_translator_file(str(TRANSLATOR_DIRECTORY / f"steppe_h3_to_flux_2_200M_{kind}.safetensors"), dtype)
    return translator.model.to("cuda").eval()


def full_noise(latents: torch.Tensor, seed: int = NOISE_SEED) -> torch.Tensor:
    """
    args:
        latents: [1, 24, 1, h, w]
    returns:
        noise: [1, 32, 2 h_padded, 2 w_padded], exactly the node's noise draw
    """
    padded = pad_to_window_grid(latents[:, :, 0])
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((1, 32, 2 * padded.shape[2], 2 * padded.shape[3]), generator=generator)


def aligned_origin(height: int, width: int, row: int, column: int) -> tuple[int, int]:
    top = min(max(0, (row - CROP_TOKENS // 2) // 4 * 4), (height - CROP_TOKENS) // 4 * 4)
    left = min(max(0, (column - CROP_TOKENS // 2) // 4 * 4), (width - CROP_TOKENS) // 4 * 4)
    return top, left


def student_forward(
    model, source: torch.Tensor, noise: torch.Tensor, hff: float | None = HFF, guidance: float = 1.0
) -> torch.Tensor:
    """
    Single step translation with gradients.

    args:
        source: [N, 24, h, w], h and w multiples of 4
        noise: [N, 32, 2h, 2w]
    returns:
        latents: [N, 32, 2h, 2w], FLUX.2 model space, dtype: torch.float32
    """
    device = next(model.parameters()).device
    dtype = model.dtype
    count = source.shape[0]
    source = source.to(device)
    noise = noise.to(device)
    base = model.linear_base(source)
    hff_value = torch.full((count,), 0.0 if hff is None else hff, device=device)
    hff_mask = torch.full((count,), hff is not None, dtype=torch.bool, device=device)
    sigmas = torch.ones(count, device=device)
    guidance_value = torch.full((count,), guidance, device=device)
    velocity = model(noise.to(dtype), sigmas, source.to(dtype), base.to(dtype), hff_value, hff_mask, guidance_value)
    return model.from_residual(noise.float() - velocity.float(), base)


def to_comfy_flux(latents: torch.Tensor) -> torch.Tensor:
    """
    args:
        latents: [N, 32, H, W], FLUX.2 model space
    returns:
        latents: [N, 128, H / 2, W / 2], ComfyUI FLUX.2 latents
    """
    return FLUX_2.denormalize(latents[:, :, None])[:, :, 0]


def build_cases(labels_path: Path, output_path: Path) -> None:
    """
    labels: JSON list of {"latent": path, "row": int, "column": int, "glitch": bool, "name": str} (full image H3 tokens)
    """
    labels = json.loads(labels_path.read_text())
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae.safetensors")
    cache: dict[str, tuple] = {}
    cases = []
    for label in labels:
        if label["latent"] not in cache:
            latents = load_latent(Path(label["latent"]))
            cache.clear()
            cache[label["latent"]] = (latents, full_noise(latents), decode(h3_vae, latents))
        latents, noise, reference = cache[label["latent"]]
        height, width = latents.shape[-2:]
        top, left = aligned_origin(height, width, label["row"], label["column"])
        source = latents[:, :, 0, top : top + CROP_TOKENS, left : left + CROP_TOKENS]
        reference_crop = reference[
            top * 16 : (top + CROP_TOKENS) * 16, left * 16 : (left + CROP_TOKENS) * 16
        ].contiguous()
        target = FLUX_2.normalize(encode(flux_vae, reference_crop))[:, :, 0]
        cases.append(
            SpotCase(
                name=label["name"],
                source=source.clone(),
                noise=noise[:, :, 2 * top : 2 * (top + CROP_TOKENS), 2 * left : 2 * (left + CROP_TOKENS)].clone(),
                target=target.clone(),
                reference=reference_crop,
                spot=(label["row"] - top, label["column"] - left),
                glitch=label["glitch"],
            )
        )
        print("case", label["name"], "origin", (top, left), "spot", cases[-1].spot, flush=True)
    torch.save(cases, output_path)


if __name__ == "__main__":
    import sys

    with torch.inference_mode():
        build_cases(Path(sys.argv[1]), Path(sys.argv[2]))
