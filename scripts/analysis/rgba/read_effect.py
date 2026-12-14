"""Measure sensitivity to the learned projections at each resolution without retraining."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from probe import vae_for

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from grayscale import describe
from robustness import corpus, pixels

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "read_effect"


def partitions(model: nn.Module) -> dict[str, list[nn.Module]]:
    """Partition trained read-only connections by phase, scale and position within a residual block."""
    result = {}
    for phase, links, spans, cuts in [
        (
            "encoder",
            model.alpha.encode_links,
            (0, 5, 10, 15, 26),
            (1, 3, 6, 8, 11, 13, 16, 18, 20, 23),
        ),
        (
            "decoder",
            model.alpha.decode_links,
            (0, 12, 19, 26, 34),
            (1, 4, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31),
        ),
    ]:
        if len(links) == 4:
            positions = list(range(4)) if phase == "encoder" else list(reversed(range(4)))
            for level, i in enumerate(positions):
                module = links[i]
                assert module.write is None
                if module.read is not None:
                    result[f"{phase}_{2**level}x"] = [module.read]
        else:
            assert len(links) == spans[-1]
            for i, (start, end) in enumerate(zip(spans[:-1], spans[1:], strict=True)):
                modules = [b.projection for b in links[start:end] if b.projection is not None]
                level = i if phase == "encoder" else 3 - i
                if modules:
                    result[f"{phase}_{2**level}x"] = modules
            first = [links[i].projection for i in cuts if links[i].projection is not None]
            if first:
                result[phase + "_internal"] = first
        all_layers = [
            item
            for key, value in result.items()
            if key.startswith(phase + "_") and key.endswith("x")
            for item in value
        ]
        if all_layers:
            result[phase] = all_layers
    result["all"] = result.get("encoder", []) + result.get("decoder", [])
    assert result["all"]
    return result


@torch.inference_mode()
def measure(name: str) -> dict:
    model, digest = vae_for(name)
    groups = partitions(model)
    _, held, labels = corpus(False)
    rgb = pixels(held, "cuda")
    target = rgb[:, 3:]
    categories = labels
    native = torch.tensor(np.isin(categories, ["text", "art", "cutout", "soft"]), device="cuda")

    def forward() -> torch.Tensor:
        """Decode straight RGBA [N,4,H,W] into [0,1] with the selected connections."""
        result = torch.cat([model.decode(model.encode(x)) for x in rgb.split(16)])
        assert torch.isfinite(result).all()
        return result.clamp(0, 1)

    reference = forward()
    base = reference[:, 3:]
    result = dict(weights=digest, groups={}, clean=describe(target, base, categories))
    for label, blocks in groups.items():
        saved = [p.weight.clone() for p in blocks]
        try:
            for p in blocks:
                p.weight.zero_()
            altered = forward()
        finally:
            for p, original in zip(blocks, saved, strict=True):
                p.weight.copy_(original)
        assert torch.equal(reference[:, :3], altered[:, :3]), label
        details = describe(target, altered[:, 3:], categories)
        delta = (altered[native, 3:] - base[native]).abs().mean((1, 2, 3))
        details.update(
            count=len(blocks), delta=float(delta.mean()), se=float(delta.std() / len(delta) ** 0.5)
        )
        result["groups"][label] = details
        print(
            name,
            label,
            len(blocks),
            *[
                round(v, 5)
                for v in (
                    details["delta"],
                    details["se"],
                    details["native"]["mae"],
                    details["native"]["edge"],
                    details["strokes"]["thin_dice"],
                )
            ],
            flush=True,
        )
    assert torch.equal(forward(), reference)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for name in args.names:
        report = measure(name)
        (OUT / (name + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
