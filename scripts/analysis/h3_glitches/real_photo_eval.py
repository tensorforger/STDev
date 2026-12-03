"""
Collateral check of a weight edit on real photos: Axis 1024 ground truth images, H3 encoded, translated by the original
and the edited student (delta added to the weight), decoded with the FLUX.2 small decoder; paired PSNR / mean Lab
distance against the ground truth and the PSNR between the two translations.

usage: python real_photo_eval.py prepare COUNT
       python real_photo_eval.py evaluate EDIT_FILE [EDIT_FILE ...]   (files saved by fit_rank1.py)
"""

import sys

import numpy as np
import torch
from common import Path, decode, encode, load_vae, srgb_to_lab
from harness import load_student, student_forward, to_comfy_flux
from PIL import Image
from saved_edits import apply_saved_edit, edit_name

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

TEMPORARY = ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches"
AXIS = BENCHMARK_DATA_DIRECTORY / Path("axis_v1_1k_flux2_2x/ground_truth")


def psnr(image_a: torch.Tensor, image_b: torch.Tensor) -> float:
    return float(-10 * torch.log10((image_a - image_b).pow(2).mean()))


def prepare(count: int) -> None:
    vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    paths = sorted(AXIS.glob("*.png"))[:: len(list(AXIS.glob("*.png"))) // count][:count]
    images, latents = [], []
    for path in paths:
        image = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")) / 255.0).float()
        images.append(image)
        latents.append(encode(vae, image)[:, :, 0])
    torch.save({"images": images, "latents": latents}, TEMPORARY / "axis_eval.pt")
    print(len(images), "images", tuple(images[0].shape))


def translate_all(model, latents: list[torch.Tensor], vae) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    images = []
    for source in latents:
        noise = torch.randn((1, 32, 2 * source.shape[2], 2 * source.shape[3]), generator=generator)
        images.append(decode(vae, to_comfy_flux(student_forward(model, source, noise))))
    return images


def evaluate(edit_paths: list[str]) -> None:
    data = torch.load(TEMPORARY / "axis_eval.pt")
    model = load_student()
    vae = load_vae("flux2-vae_small.safetensors")
    baseline = translate_all(model, data["latents"], vae)
    truth = data["images"]
    baseline_psnr = np.array([psnr(image, gt) for image, gt in zip(baseline, truth)])
    baseline_lab = np.array(
        [
            float((srgb_to_lab(image.clamp(0, 1)) - srgb_to_lab(gt)).norm(dim=-1).mean())
            for image, gt in zip(baseline, truth)
        ]
    )
    print(f"baseline: PSNR {baseline_psnr.mean():.3f} dB  mean Lab distance {baseline_lab.mean():.3f}")
    for specification in edit_paths:
        path, _, scale_text = specification.partition(":")
        scale = float(scale_text or 1.0)
        edit = torch.load(path)
        restore = apply_saved_edit(model, edit, scale)
        edited = translate_all(model, data["latents"], vae)
        restore()
        edited_psnr = np.array([psnr(image, gt) for image, gt in zip(edited, truth)])
        edited_lab = np.array(
            [
                float((srgb_to_lab(image.clamp(0, 1)) - srgb_to_lab(gt)).norm(dim=-1).mean())
                for image, gt in zip(edited, truth)
            ]
        )
        difference = edited_psnr - baseline_psnr
        standard_error = difference.std(ddof=1) / len(difference) ** 0.5
        agreement = np.mean([psnr(a, b) for a, b in zip(edited, baseline)])
        print(
            f"{edit_name(edit, scale):28s} PSNR vs GT {edited_psnr.mean():.3f} (paired diff {difference.mean():+.3f} +- {1.96 * standard_error:.3f}) "
            f"Lab {edited_lab.mean():.3f} ({edited_lab.mean() - baseline_lab.mean():+.3f})  PSNR edited vs original {agreement:.1f} dB"
        )


if __name__ == "__main__":
    with torch.inference_mode():
        if sys.argv[1] == "prepare":
            prepare(int(sys.argv[2]))
        else:
            evaluate(sys.argv[2:])
