"""Trace the spatial distribution of decoder perturbations through successive layers."""

import argparse
import json
import sys

import torch
import torch.nn.functional as functional
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from noise import decode, encode, load_images, model_for

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise"


def layers(model: nn.Module) -> dict[str, nn.Module]:
    if hasattr(model, "posterior"):
        return {
            f"{index}_{type(layer).__name__}": layer for index, layer in enumerate(model.decoder)
        }
    decoder = model.model.decoder
    return {
        "conv_in": decoder.conv_in,
        "mid_res_1": decoder.mid_block.resnets[0],
        "mid_attention": decoder.mid_block.attentions[0],
        "mid_res_2": decoder.mid_block.resnets[1],
        **{f"up_{i}": layer for i, layer in enumerate(decoder.up_blocks)},
        "norm": decoder.conv_norm_out,
        "activation": decoder.conv_act,
        "conv_out": decoder.conv_out,
    }


def regions(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU RGB [B,3,256,256] in [0,1] to two sets of cell indices [B,K]."""
    smooth = functional.avg_pool2d(images, 3, 1, 1, count_include_pad=False)
    energy = sum(component.square() for component in torch.gradient(smooth, dim=(2, 3))).mean(
        1, keepdim=True
    )
    order = functional.avg_pool2d(energy, 8).flatten(1).argsort(dim=1)
    return order[:, :512], order[:, -102:]


@torch.inference_mode()
def measure(name: str) -> dict:
    model = model_for(name, "cpu")
    calibration = json.loads((ROOT / "4klsdb_256_64_24_cpu" / name / "metrics.json").read_text())
    scale = torch.tensor(calibration["deviation"])[None, :, None, None]
    source = load_images("4klsdb", 64, 256)[calibration["indices"]]
    white = torch.randn(len(source), 32, 32, 32, generator=torch.Generator().manual_seed(9))
    store = {}
    handles = []

    def record(label: str, features: torch.Tensor) -> None:
        """Paired clean and noisy feature maps [2B,C,H,W] to pooled error energy [B,1024]."""
        clean, noisy = features.float().chunk(2)
        energy = (noisy - clean).square().mean(1, keepdim=True)
        assert energy.shape[-1] % 32 == 0
        store.setdefault(label, []).append(
            functional.avg_pool2d(energy, energy.shape[-1] // 32).flatten(1)
        )

    def capture(layer: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        """Hook for [2B,C,H,W] decoder stages, clean first."""
        record(labels[layer], output)

    selected = layers(model)
    labels = {layer: label for label, layer in selected.items()}
    for layer in selected.values():
        handles.append(layer.register_forward_hook(capture))
    for batch, noise in zip(source.split(2), white.split(2), strict=True):
        z = encode(model, batch)
        pair = torch.cat((z, z + noise * scale * 0.1))
        record("latents", pair)
        output = decode(model, pair)
        record("RGB", output)
    for handle in handles:
        handle.remove()
    low, high = regions(source)
    result = {}
    for label, parts in store.items():
        energy = torch.cat(parts)
        flat = energy.gather(1, low).mean(1).sqrt()
        edge = energy.gather(1, high).mean(1).sqrt()
        ratio = edge / flat
        result[label] = dict(
            edge_vs_flat=float(ratio.mean()),
            median=float(ratio.median()),
            count=len(ratio),
            per_image=ratio.tolist(),
        )
        print(
            name, label, round(float(ratio.mean()), 3), round(float(ratio.median()), 3), flush=True
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    root = ROOT / "edges"
    root.mkdir(exist_ok=True, parents=True)
    for name in args.models:
        result = measure(name)
        (root / f"{name}_stages.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
