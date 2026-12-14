"""Estimate fixed normalizer parameters on 4KLSDB before local VAE initialization."""

import argparse
import sys

import torch
from diffusers import AutoencoderKLFlux2
from torch import nn

from stdev.paths import MODELS_DIRECTORY, REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from noise import load_images

DESTINATION = TRAINING_DATA_DIRECTORY / "ar09_flux2_calibration"


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true", help="Calibrate the original full decoder")
    group.add_argument("--kvae", action="store_true", help="Calibrate KVAE-2D-3.0")
    args = parser.parse_args()
    if args.kvae:
        from stdev.vaes.kvae_image_model import KVAEImage

        model = KVAEImage.from_directory(MODELS_DIRECTORY / "KVAE-2D-3.0")
        destination = TRAINING_DATA_DIRECTORY / "ar09_kvae_calibration" / "moments.pt"
    else:
        source = MODELS_DIRECTORY / ("FLUX.2-klein-4B/vae" if args.full else "FLUX.2-small-decoder")
        model = AutoencoderKLFlux2.from_pretrained(source, local_files_only=True)
        destination = DESTINATION / ("moments_full.pt" if args.full else "moments.pt")
    model.to(memory_format=torch.channels_last).eval()
    names = {
        layer: name for name, layer in model.named_modules() if isinstance(layer, nn.GroupNorm)
    }
    assert len(names) == 52
    statistics = {name: [] for name in names.values()}

    def collect(layer: nn.GroupNorm, inputs: tuple[torch.Tensor, ...]) -> None:
        """FP32 [B,C,H,W] or [B,C,HW] feature maps to pooled first and second moments."""
        groups = inputs[0].reshape(len(inputs[0]), layer.num_groups, -1)
        variance, center = torch.var_mean(groups, dim=(0, 2), unbiased=False)
        statistics[names[layer]].append(torch.stack([center, variance + center.square()]))

    handles = [layer.register_forward_pre_hook(collect) for layer in names]
    for images in load_images("4klsdb", 16, 192).split(2):
        if args.kvae:
            model.decode(model.encode(images * 2 - 1))
        else:
            moments = model.quant_conv(model.encoder(images * 2 - 1))
            model.decoder(model.post_quant_conv(moments.chunk(2, 1)[0]))
    for handle in handles:
        handle.remove()
    output = {}
    for name, parts in statistics.items():
        assert len(parts) == 8
        estimates = torch.stack(parts).mean(0)
        assert estimates.shape == (2, 32) and torch.isfinite(estimates).all()
        assert (estimates[1] > estimates[0].square()).all()
        output[name] = estimates

    destination.parent.mkdir(exist_ok=True, parents=True)
    temporary = destination.with_suffix(".tmp")
    torch.save(output, temporary)
    temporary.replace(destination)
    print("Calibrated", len(output), "normalizers at", destination)


if __name__ == "__main__":
    main()
