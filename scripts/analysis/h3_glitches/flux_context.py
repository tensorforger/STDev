"""
Non-locality of the FLUX.2 VAE (GroupNorm statistics over the whole image, global mid-block attention) and what the
translators learned about it. For high resolution photos at ~4 MP:
(a) FLUX.2 latents of 1024 crop regions encoded as part of the whole image vs encoded as separate 1024 images
    (relative difference, flat vs busy tokens, glitch colour directions),
(b) the pixel effect: crop encodings spliced into the whole image latent, both decoded by the same full size decoder,
(c) which of the two targets the base translator and the resolution fine-tune reproduce.

usage: python flux_context.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402
import torch.nn.functional as functional  # noqa: E402
from colour_analysis import flatness, pooled_lab  # noqa: E402
from posterior import H3Posterior  # noqa: E402
from posterior_stats import load_photo  # noqa: E402
from residual_distributions import PHOTOS, TEMPORARY  # noqa: E402
from teacher_eval import load_teacher, translate  # noqa: E402

from stdev.vaes.flux_2_vae import Flux2VAE  # noqa: E402

FLUX_VAE_DIRECTORY = "/home/user/ML/STDev/models/FLUX.2-klein-4B/vae"
CROP = 1024
BORDER = 8


def main() -> None:
    posterior = H3Posterior()
    flux = Flux2VAE(FLUX_VAE_DIRECTORY, device="cuda", dtype=torch.bfloat16)
    glitch_directions = torch.load(TEMPORARY / "glitch_directions.pt")["directions"][:3]
    models = {name: load_teacher(name) for name in ("base", "resolutions")}
    totals: dict[str, list] = {}
    for name in PHOTOS:
        image = load_photo(name, 4.0)
        height, width = image.shape[0] // 32 * 32, image.shape[1] // 32 * 32
        image = image[:height, :width]
        pixels = image.permute(2, 0, 1)[None]
        whole = flux.encode(pixels)[:, :, 0].cpu()  # [1, 32, H / 8, W / 8]
        spliced = whole.clone()
        cropped_regions = []
        for top in range(0, height - CROP + 1, CROP):
            for left in range(0, width - CROP + 1, CROP):
                crop_latents = flux.encode(pixels[:, :, top : top + CROP, left : left + CROP])[:, :, 0].cpu()
                region = (
                    slice(top // 8 + BORDER, (top + CROP) // 8 - BORDER),
                    slice(left // 8 + BORDER, (left + CROP) // 8 - BORDER),
                )
                spliced[0, :, region[0], region[1]] = crop_latents[0, :, BORDER:-BORDER, BORDER:-BORDER]
                cropped_regions.append(region)
        h3_mean, _ = posterior.encode(image)
        outputs = {model_name: translate(model, h3_mean) for model_name, model in models.items()}
        decoded_whole = flux.decode(whole[:, :, None]).cpu()[0].permute(1, 2, 0)
        decoded_spliced = flux.decode(spliced[:, :, None]).cpu()[0].permute(1, 2, 0)
        delta_e = (pooled_lab(decoded_whole) - pooled_lab(decoded_spliced)).norm(dim=0)  # [H / 16, W / 16]
        detail = flatness(decoded_whole)
        flat_threshold = detail.quantile(0.3)
        for region in cropped_regions:
            difference = (whole - spliced)[0, :, region[0], region[1]]
            reference = whole[0, :, region[0], region[1]]
            pooled_difference = functional.avg_pool2d(difference[None], 2)[0]  # [32, h / 2, w / 2]
            token_rows = slice(region[0].start // 2, region[0].stop // 2)
            token_columns = slice(region[1].start // 2, region[1].stop // 2)
            region_delta_e = delta_e[token_rows, token_columns]
            region_flat = detail[token_rows, token_columns] <= flat_threshold
            pooled_norm = pooled_difference.norm(dim=0)
            entry = {
                "relative_rms": float(difference.pow(2).mean().sqrt() / reference.pow(2).mean().sqrt()),
                "pooled_norm_flat": float(pooled_norm[region_flat].mean()) if region_flat.any() else float("nan"),
                "pooled_norm_busy": float(pooled_norm[~region_flat].mean()),
                "glitch_direction_share": float(
                    (pooled_difference.flatten(1).T @ glitch_directions.T).pow(2).sum() / pooled_difference.pow(2).sum()
                ),
                "delta_e_mean": float(region_delta_e.mean()),
                "delta_e_flat": float(region_delta_e[region_flat].mean()) if region_flat.any() else float("nan"),
                "delta_e_p99": float(region_delta_e.flatten().quantile(0.99)),
            }
            for model_name, output in outputs.items():
                generated = output[0, :, region[0], region[1]]
                entry[f"{model_name}_to_whole"] = float((generated - reference).pow(2).mean().sqrt())
                entry[f"{model_name}_to_crop"] = float(
                    (generated - spliced[0, :, region[0], region[1]]).pow(2).mean().sqrt()
                )
                entry[f"{model_name}_lowfreq_to_whole"] = float(
                    functional.avg_pool2d((generated - reference)[None], 4).pow(2).mean().sqrt()
                )
                entry[f"{model_name}_lowfreq_to_crop"] = float(
                    functional.avg_pool2d((generated - spliced[0, :, region[0], region[1]])[None], 4)
                    .pow(2)
                    .mean()
                    .sqrt()
                )
            for key, value in entry.items():
                totals.setdefault(key, []).append(value)
        print(
            f"{name:32s} {image.shape[1]}x{image.shape[0]} crops {len(cropped_regions)}  relative rms latent difference {sum(totals['relative_rms'][-len(cropped_regions) :]) / len(cropped_regions):.3f}",
            flush=True,
        )
    print("\nmeans over all crop regions:")
    for key, values in totals.items():
        finite = [value for value in values if value == value]
        print(f"  {key:30s} {sum(finite) / len(finite):.4f}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
