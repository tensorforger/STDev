"""Measure the separate CPU effects of FLUX.2 normalization and attention localization."""

import argparse
import json
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    MODELS_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from noise import load_images

DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "initial_cpu"


def measured(full: bool, fixed: bool, window: int) -> nn.Module:
    """Ablate attention and normalization independently on the same pair of models."""
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0044.py")
    implementation = sys.modules[type(run).__module__]
    source = MODELS_DIRECTORY / ("FLUX.2-klein-4B/vae" if full else "FLUX.2-small-decoder")
    model = AutoencoderKLFlux2.from_pretrained(source, local_files_only=True).eval()
    if fixed:
        path = (
            TRAINING_DATA_DIRECTORY
            / "ar09_flux2_calibration"
            / ("moments_full.pt" if full else "moments.pt")
        )
        moments = torch.load(path, weights_only=True, map_location="cpu")
        for name, layer in list(model.named_modules()):
            if isinstance(layer, nn.GroupNorm):
                if not window and name.endswith(".group_norm"):
                    affine = implementation.ChannelAffine(layer, moments[name])
                    layer = nn.Conv1d(
                        len(layer.weight), len(layer.weight), 1, groups=len(layer.weight)
                    )
                    layer.weight.copy_(affine.weight.reshape_as(layer.weight))
                    layer.bias.copy_(affine.bias)
                    model.set_submodule(name, layer)
                else:
                    model.set_submodule(name, implementation.ChannelAffine(layer, moments[name]))
    if window:
        for part in (model.encoder, model.decoder):
            layer = implementation.WindowAttention(part.mid_block.attentions[0])
            layer.window = window
            part.mid_block.attentions[0] = layer
    return model.eval().to(memory_format=torch.channels_last)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean PSNR across two [N,3,H,W] tensors of RGB in [0,1]."""
    return float((-10 * (a - b).square().mean((1, 2, 3)).clamp_min(1e-14).log10()).mean())


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    images = load_images("4klsdb", 18, 256)[1:-1]
    result = {}
    reference_codes = None
    for fixed, window in ((False, 0), (False, 8), (True, 0), (True, 8), (True, 16)):
        model = measured(args.full, fixed, window)

        def decode(z: torch.Tensor) -> torch.Tensor:
            """[N,32,32,32] raw means to clipped [N,3,256,256] RGB on [0,1]."""
            return torch.cat(
                [
                    (model.decoder(model.post_quant_conv(code)) * 0.5 + 0.5).clamp(0, 1)
                    for code in z.split(2)
                ]
            )

        means = torch.cat(
            [model.quant_conv(model.encoder(x * 2 - 1)).chunk(2, dim=1)[0] for x in images.split(2)]
        )
        recon = decode(means)
        if reference_codes is None:
            reference_codes = means
            scale = means.std((0, 2, 3), keepdim=True)
            reference = recon
            teacher = model
            unchanged = reference
            teacher_output = reference
        else:
            unchanged = decode(reference_codes)
            teacher_output = torch.cat(
                [
                    (teacher.decoder(teacher.post_quant_conv(code)) * 0.5 + 0.5).clamp(0, 1)
                    for code in means.split(2)
                ]
            )
        name = f"{'affine' if fixed else 'group'}_{window}"
        values = dict(
            paired_psnr=psnr(images, recon),
            decoder_change_psnr=psnr(images, unchanged),
            encoder_change_psnr=psnr(images, teacher_output),
            color_bias=float((images - recon).mean((2, 3)).abs().mean() * 255),
            relative_rms=float(((means - reference_codes) / scale).square().mean().sqrt()),
            cosine=float(
                nn.functional.cosine_similarity(
                    (means / scale).flatten(), (reference_codes / scale).flatten(), dim=0
                )
            ),
        )
        result[name] = values
        print(name, *(round(x, 4) for x in values.values()), flush=True)
    tag = "full" if args.full else "small"
    DESTINATION.mkdir(exist_ok=True, parents=True)
    (DESTINATION / f"ablation_{tag}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
