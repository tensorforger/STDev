"""Separate changes routed through the trunk, 2× and 4× modulation using actual paired predictions."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from distill_curve import examples, load, rms
from distill_eval import ROOT, verify
from response_controls import read, write_json
from response_swap import lowpass


@torch.no_grad()
def interventions(
    model: torch.nn.Module, before: torch.Tensor, after: torch.Tensor
) -> torch.Tensor:
    """Return all [8,B,3,256,256] byte-scale RGB swaps of two FP32 [B,32,48,48] latent grids."""
    decoder = model.decoder
    inputs = [x.contiguous(memory_format=torch.channels_last) for x in (before, after)]
    channels = decoder[2].out_channels // 4
    fine_channels = decoder[5].out_channels // 4
    states = [decoder.condition(z).split((2 * channels, 2 * fine_channels), dim=1) for z in inputs]
    out = {}
    for i, z in enumerate(inputs):
        trunk = decoder[1](decoder[0](z))
        first = decoder[3](decoder[2](trunk))
        for j in range(2):
            middle = decoder[4](decoder.modulate(first, states[j][0], 2))
            second = decoder[6](decoder[5](middle))
            for k in range(2):
                fine = decoder[7](decoder.modulate(second, states[k][1], 4))
                finish = getattr(decoder, "finish", None)
                value = finish(fine) if finish else decoder[9](decoder[8](fine))
                if i == j == k:
                    torch.testing.assert_close(value, model.reconstruct(inputs[i]), rtol=0, atol=0)
                out[i + 2 * j + 4 * k] = (
                    ((value[:, :, 64:-64, 64:-64] + 1) * 0.5).clamp(0, 1).mul(255)
                )
    return torch.stack([out[i] for i in range(8)])


def contributions(images: torch.Tensor, target: torch.Tensor) -> dict:
    """Allocate the [8,N,3,H,W] change in byte units among its three inputs, versus [N,3,H,W] teacher change."""
    delta = images[7] - images[0]
    parts = []
    for bit in (1, 2, 4):
        terms = []
        for index in range(8):
            if index & bit:
                continue
            weight = 1 / 6 if index.bit_count() == 1 else 1 / 3
            terms.append((images[index | bit] - images[index]) * weight)
        parts.append(sum(terms))
    torch.testing.assert_close(sum(parts), delta, rtol=1e-5, atol=5e-5)
    energy = delta.square().mean((1, 2, 3))
    parallel = torch.stack([(d * delta).mean((1, 2, 3)) for d in parts])
    fraction = parallel.sum(1) / energy.sum()
    assert abs(float(fraction.sum()) - 1) < 1e-5
    response = [rms(images[i] - images[0] - target) for i in range(8)]
    return dict(
        shares=fraction.tolist(),
        rms=[rms(d) for d in parts],
        response=response,
        per_image=(parallel / energy).tolist(),
        total_rms=rms(delta),
        teacher_rms=rms(target),
    )


def measure(name: str, smoke: bool) -> None:
    inputs, references = examples()
    model = load(name, "model")
    count = 2 if smoke else len(inputs["photo"])
    images = torch.cat(
        [
            interventions(model, inputs["photo"][i : i + 2], inputs["steppe"][i : i + 2])
            for i in range(0, count, 2)
        ],
        dim=1,
    )
    target = references["steppe"][:count] - references["photo"][:count]
    all_rgb = contributions(images, target)
    fine = images - lowpass(images.flatten(0, 1)).reshape_as(images)
    detail = contributions(fine, target - lowpass(target))
    if not smoke:
        record = read(ROOT / "curves" / (name + "_model.json"))
        for column, row in (("response", all_rgb), ("fine_response", detail)):
            np.testing.assert_allclose(row["response"][7], record[column], atol=1e-4)
        write_json(
            ROOT / "paths" / (name + ".json"),
            dict(name=name, weights=verify(name), count=count, rgb=all_rgb, detail=detail),
        )
    for label, row in (("RGB", all_rgb), ("detail", detail)):
        print(
            name,
            label,
            {k: np.round(v, 5).tolist() for k, v in row.items() if k != "per_image"},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name in args.models:
        measure(name, args.smoke)
