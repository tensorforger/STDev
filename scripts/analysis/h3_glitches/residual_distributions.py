"""
Distribution of the residuals the models were trained to generate, on the same real images:
- cross-VAE target of the H3 translator: r = (x_flux - linear_base(h3_mode) - residual_mean) / residual_std
- single-VAE target of the Steppe-Flux.2 upscaler: r = (x_flux - bilinear(x_flux_lr)) / residual_std
and the residuals both 1-step models generate on these inputs (hff 0.9, seed 4), at 1024 (Axis) and for high resolution
photos at ~1 MP and ~4 MP (same content, two scales).

usage: python residual_distributions.py build      (encodes and runs the models, caches tensors)
       python residual_distributions.py analyze
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as functional
from common import Path, encode, load_vae
from PIL import Image
from posterior import H3Posterior
from posterior_stats import load_photo
from steppe import UpscaleSettings, load_upscaler_file
from steppe.latent_spaces import FLUX_2
from steppe.translation import TranslateSettings, load_translator_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

TEMPORARY = ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches"
AXIS = BENCHMARK_DATA_DIRECTORY / Path("axis_v1_1k_flux2_2x")
TRANSLATOR = "/home/user/ML/Steppe-H3-to-Flux.2/steppe_h3_to_flux_2_200M_1step.safetensors"
UPSCALER = "/home/user/ML/Steppe-Flux.2/steppe_flux_2_200M_1step.safetensors"
PHOTOS = [
    "human_014.jpg",
    "human_046.jpg",
    "human_073.jpg",
    "night&neon_051.jpg",
    "robotics_047.jpg",
    "vehicles_084.jpg",
    "actual_pano_from_real_life.jpg",
]
AXIS_STRIDE = 5
GAUSSIAN_TAIL = {4: 6.33e-5, 6: 1.97e-9}


def resize(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return (
        functional.interpolate(
            image.permute(2, 0, 1)[None], size=(height, width), mode="bicubic", antialias=True, align_corners=False
        )[0]
        .permute(1, 2, 0)
        .clamp(0, 1)
    )


@torch.no_grad()
def build() -> None:
    posterior = H3Posterior()
    flux_vae = load_vae("flux2-vae.safetensors")
    translator = load_translator_file(TRANSLATOR, torch.bfloat16)
    upscaler = load_upscaler_file(UPSCALER, torch.bfloat16)
    samples: dict[str, list] = {}

    def add(
        group: str, image: torch.Tensor | None, x_flux: torch.Tensor, x_flux_lr: torch.Tensor, h3_mode: torch.Tensor
    ) -> None:
        """
        x_flux: [1, 32, H, W], x_flux_lr: [1, 32, H / 2, W / 2], h3_mode: [1, 24, 1, H / 2, W / 2]
        """
        translator.model.to("cuda")
        translated = translator.translate(h3_mode, TranslateSettings(hff=0.9, seed=4), "cuda")
        translator.model.to("cpu")
        upscaler.model.to("cuda")
        upscaled = upscaler.upscale(
            FLUX_2.denormalize(x_flux_lr[:, :, None])[:, :, 0],
            UpscaleSettings(spatial=True, hff=0.9, guidance=1.0, seed=4),
            "cuda",
        )
        upscaler.model.to("cpu")
        samples.setdefault(group, []).append(
            {
                "x_flux": x_flux.half(),
                "x_flux_lr": x_flux_lr.half(),
                "h3_mode": h3_mode[:, :, 0].half(),
                "translated": FLUX_2.normalize(translated[:, :, None])[:, :, 0].half(),
                "upscaled": FLUX_2.normalize(upscaled[:, :, None])[:, :, 0].half(),
            }
        )

    hr_latents = torch.load(AXIS / "latents_hr.pt", map_location="cpu")
    lr_latents = torch.load(AXIS / "latents.pt", map_location="cpu")
    names = json.loads((AXIS / "manifest.json").read_text())["sample_names"]
    for index in range(0, len(names), AXIS_STRIDE):
        image = torch.from_numpy(
            np.asarray(Image.open(AXIS / "ground_truth" / f"{names[index]}.png").convert("RGB")) / 255.0
        ).float()
        mean, _ = posterior.encode(image)
        add("axis_1024", image, hr_latents[index : index + 1], lr_latents[index : index + 1], mean)
    print("axis done", len(samples["axis_1024"]), flush=True)
    for name in PHOTOS:
        for megapixels in (1.0, 4.0):
            image = load_photo(name, megapixels)
            if image.shape[0] % 32 or image.shape[1] % 32:
                image = image[: image.shape[0] // 32 * 32, : image.shape[1] // 32 * 32]
            x_flux = FLUX_2.normalize(encode(flux_vae, image))[:, :, 0]
            x_flux_lr = FLUX_2.normalize(encode(flux_vae, resize(image, image.shape[0] // 2, image.shape[1] // 2)))[
                :, :, 0
            ]
            mean, _ = posterior.encode(image)
            add(f"photos_{int(megapixels)}mp", image, x_flux, x_flux_lr, mean)
        print("photo", name, flush=True)
    torch.save(
        {
            "samples": samples,
            "translator_buffers": {
                key: getattr(translator.model, key).float() for key in ("residual_mean", "residual_std")
            }
            | {
                "linear_weight": translator.model.linear_base.weight.float(),
                "linear_bias": translator.model.linear_base.bias.float(),
            },
            "upscaler_residual_std": torch.tensor(upscaler.model.config.residual_std, dtype=torch.float32).view(
                1, -1, 1, 1
            ),
        },
        TEMPORARY / "residual_sets.pt",
    )


def linear_base(h3_mode: torch.Tensor, buffers: dict) -> torch.Tensor:
    padded = functional.pad(h3_mode.float(), [1, 1, 1, 1], mode="replicate")
    return functional.pixel_shuffle(functional.conv2d(padded, buffers["linear_weight"], buffers["linear_bias"]), 2)


def residual_sets(data: dict, group: str) -> dict[str, list[torch.Tensor]]:
    """
    returns:
        name -> list of [32, H, W] normalized residuals (targets and generated) per image
    """
    buffers = data["translator_buffers"]
    flux_std = data["upscaler_residual_std"]
    result: dict[str, list] = {"h3_target": [], "h3_generated": [], "flux_target": [], "flux_generated": []}
    for sample in data["samples"][group]:
        base_h3 = linear_base(sample["h3_mode"], buffers) + buffers["residual_mean"]
        base_flux = functional.interpolate(
            sample["x_flux_lr"].float(), scale_factor=2, mode="bilinear", align_corners=False
        )
        x = sample["x_flux"].float()
        result["h3_target"].append(((x - base_h3) / buffers["residual_std"])[0])
        result["h3_generated"].append(((sample["translated"].float() - base_h3) / buffers["residual_std"])[0])
        result["flux_target"].append(((x - base_flux) / flux_std)[0])
        result["flux_generated"].append(((sample["upscaled"].float() - base_flux) / flux_std)[0])
    return result


def low_frequency(residual: torch.Tensor, factor: int) -> torch.Tensor:
    """
    returns:
        pooled: [32, H / factor, W / factor], mean over factor x factor FLUX tokens (factor 2 = one H3 token = 16 px)
    """
    return functional.avg_pool2d(residual[None], factor)[0]


def detail_map(latents: torch.Tensor) -> torch.Tensor:
    """
    returns:
        detail: [H / 2, W / 2], token level high frequency energy of the FLUX.2 target (flat vs busy content)
    """
    blurred = functional.avg_pool2d(functional.pad(latents[None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0]
    return functional.avg_pool2d((latents - blurred).pow(2).sum(0, keepdim=True)[None], 2)[0, 0].sqrt()


def kurtosis_and_skew(values: torch.Tensor) -> tuple[float, float]:
    centered = values - values.mean()
    variance = centered.pow(2).mean()
    return float(centered.pow(4).mean() / variance.pow(2) - 3), float(centered.pow(3).mean() / variance.pow(1.5))


def describe(residuals: list[torch.Tensor], details: list[torch.Tensor]) -> dict:
    stacked = torch.cat([residual.flatten(1) for residual in residuals], dim=1)  # [32, tokens]
    channel_stats = [kurtosis_and_skew(stacked[channel]) for channel in range(stacked.shape[0])]
    absolute = stacked.abs()
    pooled_16 = torch.cat([low_frequency(residual, 2).flatten(1) for residual in residuals], dim=1)
    pooled_32 = torch.cat([low_frequency(residual, 4).flatten(1) for residual in residuals], dim=1)
    token_norm = pooled_16.norm(dim=0)
    detail = torch.cat([value.flatten() for value in details])
    flat = detail <= detail.quantile(0.2)
    busy = detail >= detail.quantile(0.8)
    return {
        "std": round(float(stacked.std()), 3),
        "mean_abs_channel_mean": round(float(stacked.mean(dim=1).abs().mean()), 3),
        "excess_kurtosis_mean": round(float(np.mean([value[0] for value in channel_stats])), 2),
        "excess_kurtosis_max": round(float(np.max([value[0] for value in channel_stats])), 2),
        "abs_skew_mean": round(float(np.mean([abs(value[1]) for value in channel_stats])), 2),
        "tail_4sd_x_gauss": round(
            float((absolute > 4 * stacked.std(dim=1, keepdim=True)).float().mean()) / GAUSSIAN_TAIL[4], 1
        ),
        "tail_6sd_x_gauss": round(
            float((absolute > 6 * stacked.std(dim=1, keepdim=True)).float().mean()) / GAUSSIAN_TAIL[6], 0
        ),
        "p99_99_abs": round(float(absolute.flatten().kthvalue(int(0.9999 * absolute.numel())).values), 2),
        "max_abs": round(float(absolute.max()), 1),
        "low_freq_share_16px": round(float(pooled_16.pow(2).sum() * 4 / stacked.pow(2).sum()), 3),
        "low_freq_share_32px": round(float(pooled_32.pow(2).sum() * 16 / stacked.pow(2).sum()), 3),
        "low_freq_token_norm_p999_over_median": round(float(token_norm.quantile(0.999) / token_norm.median()), 2),
        "low_freq_token_norm_kurtosis": round(kurtosis_and_skew(token_norm)[0], 1),
        "low_freq_rms_flat": round(float(token_norm[flat].pow(2).mean().sqrt()), 3),
        "low_freq_rms_busy": round(float(token_norm[busy].pow(2).mean().sqrt()), 3),
    }


def error_tails(generated: list[torch.Tensor], target: list[torch.Tensor], details: list[torch.Tensor]) -> dict:
    """Low frequency (16 px) error of the generated residual against the target: where colour is invented wrongly."""
    error = torch.cat([low_frequency(g - t, 2).norm(dim=0).flatten() for g, t in zip(generated, target)])
    target_norm = torch.cat([low_frequency(t, 2).norm(dim=0).flatten() for t in target])
    detail = torch.cat([value.flatten() for value in details])
    flat = detail <= detail.quantile(0.2)
    return {
        "lf_error_rms": round(float(error.pow(2).mean().sqrt()), 3),
        "lf_error_rms_over_target_lf_rms": round(
            float(error.pow(2).mean().sqrt() / target_norm.pow(2).mean().sqrt()), 3
        ),
        "lf_error_p999": round(float(error.quantile(0.999)), 3),
        "lf_error_p999_over_median": round(float(error.quantile(0.999) / error.median()), 2),
        "lf_error_rms_flat": round(float(error[flat].pow(2).mean().sqrt()), 3),
    }


def analyze() -> None:
    data = torch.load(TEMPORARY / "residual_sets.pt")
    report = {}
    for group in data["samples"]:
        sets = residual_sets(data, group)
        details = [detail_map(sample["x_flux"].float()[0]) for sample in data["samples"][group]]
        report[group] = {name: describe(values, details) for name, values in sets.items()}
        report[group]["h3_error"] = error_tails(sets["h3_generated"], sets["h3_target"], details)
        report[group]["flux_error"] = error_tails(sets["flux_generated"], sets["flux_target"], details)
        print(f"\n=== {group} ({len(details)} images)")
        keys = list(report[group]["h3_target"])
        print(f"{'':40s}" + "".join(f"{name:>15s}" for name in sets))
        for key in keys:
            print(f"{key:40s}" + "".join(f"{report[group][name][key]:>15}" for name in sets))
        for name in ("h3_error", "flux_error"):
            print(name, json.dumps(report[group][name]))
    (TEMPORARY / "residual_distributions.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    with torch.inference_mode():
        build() if sys.argv[1] == "build" else analyze()
