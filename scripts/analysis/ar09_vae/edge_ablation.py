"""Separate FLUX.2's response to latent errors from its clean global context."""

import argparse
import json
import sys

import torch
import torch.nn.functional as functional
from torch import nn

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from edge_stages import ROOT, regions
from noise import decode, encode, load_images, model_for


def fixed_statistics(
    layer: nn.GroupNorm, inputs: tuple[torch.Tensor], output: torch.Tensor
) -> torch.Tensor:
    """Hold GroupNorm statistics at the clean value for paired [2B,C,...] features."""
    clean, changed = inputs[0].chunk(2)
    normalized = output.chunk(2)[0]
    batch, channels = clean.shape[:2]
    grouped = clean.reshape(batch, layer.num_groups, -1)
    gain = (grouped.var(2, correction=0) + layer.eps).rsqrt()
    gain = gain.repeat_interleave(channels // layer.num_groups, dim=1)
    if layer.affine:
        gain = gain * layer.weight[None, :]
    delta = (changed - clean) * gain.reshape(batch, channels, *([1] * (clean.ndim - 2)))
    return torch.cat((normalized, normalized + delta))


def fixed_attention(
    layer: nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
) -> torch.Tensor:
    """Preserve the clean attention update and the changed residual in [2B,C,H,W]."""
    assert layer.residual_connection
    clean, changed = inputs[0].chunk(2)
    reference = output.chunk(2)[0]
    return torch.cat((reference, reference + (changed - clean) / layer.rescale_output_factor))


def projection(
    layer: nn.Conv2d, inputs: tuple[torch.Tensor], output: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Pre-clipping [2B,C,H,W] inputs and outputs to actual and decorrelated RGB error energy."""
    clean, altered = inputs[0].chunk(2)
    original, changed = output.chunk(2)
    delta = altered - clean
    direct = changed - original
    torch.testing.assert_close(
        functional.conv2d(delta, layer.weight, padding=1), direct, rtol=0.0001, atol=0.00002
    )
    independent = functional.conv2d(delta.square(), layer.weight.square(), padding=1)
    spatial = torch.zeros_like(direct)
    height, width = delta.shape[-2:]
    padded = functional.pad(delta, (1, 1, 1, 1))
    for row in range(3):
        for column in range(3):
            values = padded[:, :, row : row + height, column : column + width]
            contribution = functional.conv2d(
                values, layer.weight[:, :, row : row + 1, column : column + 1]
            )
            spatial.add_(contribution.square())
    return {
        "actual": direct.square(),
        "independent_sites": spatial,
        "independent_entries": independent,
    }


def pool(energy: torch.Tensor) -> torch.Tensor:
    """[B,C,H,W] error energy in model units to [B,1024] RGB byte-scale energy."""
    stride = energy.shape[-1] // 32
    return functional.avg_pool2d(energy.mean(1, keepdim=True), stride).flatten(1) * 127.5**2


@torch.inference_mode()
def measure(name: str, condition: str) -> dict:
    model = model_for(name, "cpu")
    if condition == "small":
        assert name == "flux2"
        small = model_for("flux2_small", "cpu")
        model.model.decoder = small.model.decoder
        model.model.post_quant_conv = small.model.post_quant_conv
        del small
    calibration = json.loads((ROOT / "4klsdb_256_64_24_cpu" / name / "metrics.json").read_text())
    scale = torch.tensor(calibration["deviation"])[None, :, None, None]
    source = load_images("4klsdb", 64, 256)[calibration["indices"]]
    white = torch.randn(len(source), 32, 32, 32, generator=torch.Generator().manual_seed(9))
    low, high = regions(source)
    responses = {}

    def capture(layer: nn.Conv2d, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        """Save [B,1024] pooled perturbation energy at the last projection."""
        for key, energy in projection(layer, inputs, output).items():
            responses.setdefault(key, []).append(pool(energy))

    handles = []
    if condition == "projection":
        head = model.model.decoder.conv_out if name == "flux2" else model.decoder[-2]
        assert isinstance(head, nn.Conv2d) and head.kernel_size == (3, 3)
        handles.append(head.register_forward_hook(capture))
    else:
        assert name == "flux2"
        decoder = model.model.decoder
        if condition in ("statistics", "both"):
            for layer in decoder.modules():
                if isinstance(layer, nn.GroupNorm):
                    handles.append(layer.register_forward_hook(fixed_statistics))
        if condition in ("attention", "both"):
            handles.append(decoder.mid_block.attentions[0].register_forward_hook(fixed_attention))
    decoded = []
    for batch, noise in zip(source.split(2), white.split(2), strict=True):
        z = encode(model, batch)
        pair = torch.cat((z, z + noise * scale * 0.1))
        clean, noisy = decode(model, pair).chunk(2)
        decoded.append(clean)
        responses.setdefault("output", []).append(pool(4 * (noisy - clean).square()))
    for handle in handles:
        handle.remove()
    output = {}
    for key, parts in responses.items():
        energy = torch.cat(parts)
        flat = energy.gather(1, low).mean(1).sqrt()
        edge = energy.gather(1, high).mean(1).sqrt()
        output[key] = dict(
            flat=flat.mean().item(),
            edge=edge.mean().item(),
            ratio=(edge / flat).mean().item(),
            rms=energy.mean(1).sqrt().mean().item(),
        )
    reference = ROOT / "edges" / f"{name}_clean.pt"
    clean = torch.cat(decoded)
    if condition == "small":
        assert not torch.equal(clean, torch.load(reference, map_location="cpu", weights_only=True))
    elif condition == "projection":
        torch.save(clean, reference)
    else:
        expected = torch.load(reference, map_location="cpu", weights_only=True)
        assert torch.equal(expected, clean)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument(
        "conditions", nargs="+", choices=["projection", "attention", "statistics", "both", "small"]
    )
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    root = ROOT / "edges"
    root.mkdir(exist_ok=True, parents=True)
    for condition in args.conditions:
        values = measure(args.model, condition)
        for key, row in values.items():
            print(args.model, condition, key, {k: round(v, 5) for k, v in row.items()}, flush=True)
        (root / f"{args.model}_{condition}.json").write_text(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
