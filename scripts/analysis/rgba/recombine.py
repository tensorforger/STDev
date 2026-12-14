"""Transfer real opacity codes onto unrelated photographs without retraining."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from probe import vae_for

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from robustness import corpus, pixels, render
from transparent import AXIS, background, zones

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "recombine"


def report(
    target: torch.Tensor, predicted: torch.Tensor, original: torch.Tensor, labels: np.ndarray
) -> dict:
    """Compare straight reference, prediction and clean donor [B,4,H,W] in [0,1] with fixed opacity."""
    alpha = target[:, 3:]
    actual = predicted[:, 3:]
    mask = zones(alpha)
    error = (actual - alpha).abs()
    drift = (actual - original[:, 3:]).abs()
    premul = predicted[:, :3] * actual - target[:, :3] * alpha
    magnitude = (premul.abs() + (premul - (actual - alpha)).abs()) / 2
    edges = mask["edge"]
    values = dict(
        mae=error.mean((1, 2, 3)),
        edge=(error * edges).sum((1, 2, 3)) / edges.sum((1, 2, 3)),
        change=drift.mean((1, 2, 3)),
        render_mae=magnitude.mean((1, 2, 3)),
    )
    results = {}
    groups = {key: labels == key for key in sorted(set(labels))}
    groups["native"] = np.isin(labels, ("text", "art", "cutout", "soft"))
    groups["all"] = np.ones(len(labels), dtype=bool)
    for name, ids in groups.items():
        results[name] = {key: float(v[ids].nanmean()) for key, v in values.items()}
        paired = error[ids].mean((1, 2, 3)) - (original[ids, 3:] - alpha[ids]).abs().mean((1, 2, 3))
        results[name]["increase"] = float(paired.mean())
        results[name]["increase_se"] = float(paired.std() / len(paired) ** 0.5)
    return results


@torch.inference_mode()
def measure(name: str) -> dict:
    model, digest = vae_for(name)
    assert model.separate and model.latent_channels > 32
    config = sys.modules[type(model).__module__]
    _, held, labels = corpus(False)
    selected = labels != "photo"
    inputs = pixels(held[selected], "cuda")
    labels = labels[selected]
    a = inputs[:, 3:]
    codes = background(np.arange(len(inputs)), np.load(AXIS, mmap_mode="r"))[:, 3]
    opaque = torch.cat((codes, torch.ones_like(a)), 1)
    photo = torch.cat((codes, a), 1)
    gray = torch.cat((torch.where(a == 0, 128 / 255, codes), a), 1)

    def encode(images: torch.Tensor) -> torch.Tensor:
        """Straight RGBA [B,4,256,256] in [0,1] to raw mean codes [B,C,32,32]."""
        return torch.cat([model.encode(x) for x in images.split(8)])[:, :, 0]

    def reconstruct(values: torch.Tensor) -> torch.Tensor:
        """Map [B,C,32,32] raw codes to clipped unit range [B,4,256,256] RGBA."""
        y = render(model, values, 8)
        assert torch.isfinite(y).all()
        return y

    donor = encode(inputs)
    recipient = encode(opaque)
    changed = encode(photo)
    canonical = encode(gray)
    clean = reconstruct(donor)
    direct = reconstruct(changed)
    transfer = reconstruct(torch.cat((recipient[:, :32], donor[:, 32:]), 1))
    alternate = reconstruct(torch.cat((donor[:, :32], changed[:, 32:]), 1))
    if config.ENCODER_FLOW not in ("write", "both"):
        assert torch.equal(recipient[:, :32], changed[:, :32])
    if config.ENCODER_FLOW not in ("read", "both"):
        assert torch.equal(donor[:, 32:], changed[:, 32:])
    if config.DECODER_FLOW not in ("read", "both"):
        assert torch.equal(transfer[:, 3:], clean[:, 3:])
    if config.DECODER_FLOW not in ("write", "both"):
        assert torch.equal(alternate[:, :3], clean[:, :3])
    cases = {
        "donor": (inputs, clean),
        "direct": (photo, direct),
        "canonical": (gray, reconstruct(canonical)),
        "transfer": (photo, transfer),
        "reverse": (inputs, alternate),
    }
    result = dict(
        weights=digest, encoder=config.ENCODER_FLOW, decoder=config.DECODER_FLOW, cases={}
    )
    for key, (target, guess) in cases.items():
        result["cases"][key] = report(target, guess, clean, labels)
        stats = result["cases"][key]["native"]
        print(
            name,
            key,
            *[round(stats[label], 6) for label in ("mae", "edge", "change", "render_mae")],
            flush=True,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for name in args.names:
        results = measure(name)
        (OUT / (name + ".json")).write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
