"""
Colour carried by the residuals, in pixel space: the base latents (linear base of H3 for the translator, bilinear LR
for the Steppe-Flux.2 upscaler) and both models' outputs are decoded with the FLUX.2 small decoder and compared with
the FLUX.2 oracle decode of the true latent: 16 px pooled Lab distance (dE) distribution, tails, flat regions, and the
rate of large colour errors per megapixel. Uses the tensors cached by residual_distributions.py.

usage: python colour_analysis.py
"""

import json

import torch
import torch.nn.functional as functional
from common import decode, load_vae, srgb_to_lab
from harness import to_comfy_flux
from residual_distributions import TEMPORARY, linear_base

THRESHOLDS = (6.0, 10.0, 15.0)
BASE_BINS = (0.0, 3.0, 6.0, 10.0, 15.0, 25.0, 1000.0)
FAILURE = 6.0


def conditional_failure(base_errors: list[torch.Tensor], output_errors: list[torch.Tensor]) -> list[tuple]:
    """
    returns:
        per base error bin: (bin, token share, P(output dE > FAILURE | bin)), the failure rate as a function of the colour
        correction the model has to make
    """
    base = torch.cat([value.flatten() for value in base_errors])
    output = torch.cat([value.flatten() for value in output_errors])
    rows = []
    for low, high in zip(BASE_BINS[:-1], BASE_BINS[1:]):
        selected = (base >= low) & (base < high)
        if selected.sum() == 0:
            continue
        rows.append(
            (
                f"{low:g}-{high:g}",
                round(float(selected.float().mean()), 3),
                round(float((output[selected] > FAILURE).float().mean()) * 1e4, 2),
            )
        )
    return rows


def pooled_lab(image: torch.Tensor) -> torch.Tensor:
    """
    returns:
        lab: [3, H / 16, W / 16], Lab of 16 px mean colours
    """
    return functional.avg_pool2d(srgb_to_lab(image.clamp(0, 1)).permute(2, 0, 1)[None], 16)[0]


def flatness(image: torch.Tensor) -> torch.Tensor:
    """
    returns:
        detail: [H / 16, W / 16], rms of the 16 px block luminance around its mean (flat = low)
    """
    luminance = srgb_to_lab(image.clamp(0, 1))[..., 0][None, None]
    mean = functional.avg_pool2d(luminance, 16)
    square = functional.avg_pool2d(luminance.pow(2), 16)
    return (square - mean.pow(2)).clamp_min(0).sqrt()[0, 0]


def summarize(errors: list[torch.Tensor], details: list[torch.Tensor], megapixels: float) -> dict:
    values = torch.cat([error.flatten() for error in errors])
    detail = torch.cat([value.flatten() for value in details])
    flat = detail <= detail.quantile(0.3)
    result = {
        "mean": round(float(values.mean()), 2),
        "p99": round(float(values.quantile(0.99)), 2),
        "p99_9": round(float(values.quantile(0.999)), 2),
        "max": round(float(values.max()), 1),
        "mean_flat": round(float(values[flat].mean()), 2),
        "p99_9_flat": round(float(values[flat].quantile(0.999)), 2),
    }
    for threshold in THRESHOLDS:
        result[f"per_mp_over_{int(threshold)}"] = round(float((values > threshold).sum()) / megapixels, 2)
    return result


def main() -> None:
    data = torch.load(TEMPORARY / "residual_sets.pt")
    buffers = data["translator_buffers"]
    vae = load_vae("flux2-vae_small.safetensors")
    report = {}
    for group, samples in data["samples"].items():
        errors: dict[str, list] = {"h3_base": [], "h3_translator": [], "flux_base": [], "flux_upscaler": []}
        details = []
        megapixels = 0.0
        for sample in samples:
            x = sample["x_flux"].float()
            latents = {
                "oracle": x,
                "h3_base": linear_base(sample["h3_mode"], buffers) + buffers["residual_mean"],
                "h3_translator": sample["translated"].float(),
                "flux_base": functional.interpolate(
                    sample["x_flux_lr"].float(), scale_factor=2, mode="bilinear", align_corners=False
                ),
                "flux_upscaler": sample["upscaled"].float(),
            }
            images = {name: decode(vae, to_comfy_flux(value)) for name, value in latents.items()}
            reference = pooled_lab(images["oracle"])
            for name in errors:
                errors[name].append((pooled_lab(images[name]) - reference).norm(dim=0))
            details.append(flatness(images["oracle"]))
            megapixels += images["oracle"].shape[0] * images["oracle"].shape[1] / 1e6
        report[group] = {name: summarize(values, details, megapixels) for name, values in errors.items()}
        print(f"\n=== {group} ({len(samples)} images, {megapixels:.1f} MP) 16 px dE against the FLUX.2 oracle decode")
        keys = list(report[group]["h3_base"])
        print(f"{'':22s}" + "".join(f"{name:>16s}" for name in errors))
        for key in keys:
            print(f"{key:22s}" + "".join(f"{report[group][name][key]:>16}" for name in errors))
        for model, base in (("h3_translator", "h3_base"), ("flux_upscaler", "flux_base")):
            rows = conditional_failure(errors[base], errors[model])
            report[group][f"{model}_failure_by_base_error"] = rows
            print(
                f"  {model}: base dE bin (token share, P(output dE > {FAILURE:g}) x 1e-4): "
                + "  ".join(f"{name} ({share}, {rate})" for name, share, rate in rows)
            )
    (TEMPORARY / "colour_analysis.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
