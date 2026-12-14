"""Check what the existing RGB code can preserve when given only a matte."""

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
from robustness import CATEGORIES, corpus, pixels
from strokes import counts, ratios
from transparent import zones

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "grayscale"


def describe(target: torch.Tensor, scores: torch.Tensor, categories: np.ndarray) -> dict:
    """Compare two [B,1,H,W] alpha planes in [0,1] with byte-rounded predictions."""
    guess = scores.clamp(0, 1).mul(255).round() / 255
    assert target.shape == guess.shape and guess.isfinite().all()
    error = (guess - target).abs()
    edge = zones(target)["edge"]
    mae = error.mean((1, 2, 3)).cpu().numpy()
    edge_error = ((error * edge).sum((1, 2, 3)) / edge.sum((1, 2, 3))).cpu().numpy()
    groups = {key: categories == key for key in CATEGORIES}
    groups["native"] = np.isin(categories, CATEGORIES[:4])
    result = {}
    for key, mask in groups.items():
        edges = edge_error[mask]
        result[key] = dict(
            mae=float(mae[mask].mean()),
            edge=float(np.nanmean(edges)) if np.isfinite(edges).any() else None,
        )
    a = target[categories == "text", 0].mul(255).round().byte().cpu().numpy()
    b = guess[categories == "text", 0].mul(255).round().byte().cpu().numpy()
    result["strokes"] = ratios(
        np.sum([counts(x, y, 128) for x, y in zip(a, b, strict=True)], axis=0)
    )
    return result


@torch.inference_mode()
def measure(name: str) -> None:
    vae, digest = vae_for(name)
    calibration, held, categories = corpus(False)
    source = pixels(held, "cuda")
    truth = source[:, 3:]
    outcomes = {}
    if name == "full":

        def grayscale(a: torch.Tensor) -> torch.Tensor:
            """[B,1,H,W] coverage in [0,1] to raw KVAE [B,32,1,h,w] posterior means."""
            rgba = torch.cat((a.expand(-1, 3, -1, -1), torch.ones_like(a)), 1)
            return torch.cat([vae.encode(x) for x in rgba.split(16)])

        batch = grayscale(pixels(calibration, "cuda")[:, 3:])
        raw = batch.movedim(1, -1).reshape(-1, 32).double()
        center = raw.mean(0)
        values, basis = torch.linalg.eigh(torch.cov(raw.T))
        basis = basis.flip(1)
        explained = values.flip(0).cumsum(0) / values.sum()
        codes = grayscale(truth)
        flat = codes.movedim(1, -1).double()
        for width in (1, 4, 8, 12, 16, 24, 32):
            vectors = basis[:, :width]
            projected = ((flat - center) @ vectors @ vectors.T + center).movedim(-1, 1).float()
            if width == 32:
                torch.testing.assert_close(projected, codes, atol=1e-6, rtol=0)
                projected = codes
            decoded = torch.cat(
                [vae.decode(z)[:, :3].mean(1, keepdim=True) for z in projected.split(16)]
            )
            values = describe(truth, decoded, categories)
            values["explained"] = float(explained[width - 1])
            outcomes[str(width)] = values
    else:
        decoded = torch.cat([vae.decode(vae.encode(x))[:, 3:] for x in source.split(16)])
        outcomes[name] = describe(truth, decoded, categories)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (name + ".json")).write_text(
        json.dumps(dict(weights=digest, results=outcomes), indent=2, allow_nan=False)
    )
    for label, metric in outcomes.items():
        print(
            name,
            label,
            "variance, MAE, edge, thin Dice, AIM",
            *[
                round(v, 5)
                for v in [
                    metric.get("explained", 1),
                    metric["native"]["mae"],
                    metric["native"]["edge"],
                    metric["strokes"]["thin_dice"],
                    metric["aim_transparent"]["mae"],
                ]
            ],
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    for name in parser.parse_args().names:
        measure(name)


if __name__ == "__main__":
    main()
