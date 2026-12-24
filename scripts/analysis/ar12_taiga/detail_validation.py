"""Check the cost of suppressing fine texture on real RGB targets from the training pool."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.readout import readout
from stdev.pipelines.taiga.transport import Transport
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(Path(__file__).parent))
from diagonal_energy import components, limit_grain
from full_reference import build, measure
from transfer_paths import center

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
FIRST = 576
SEED = 2981
VARIANTS = ("original", "adaptive", "fixed", "limited")


def prediction(model: Transport, frames: Tensor, noise: Tensor) -> Tensor:
    """Render the middle 512² with the original per-frame context.

    args:
        frames: [B,C,1024/s,1024/s] BF16 spatial means, stride s matching the source.
        noise: [B,32,64,64] standard normal FP32, shared across interventions.
    returns:
        rgb: clipped [B,3,512,512] FP32 unit RGB.
    """
    base = center(model.base(frames), 8)
    shared = model.guidance(center(model.context(frames), 16))
    raw = model.sample(base, shared, noise)
    pixels = readout(model.rgb, model.readout_inputs(center(frames, model.stride), raw), 0, None)
    return pixels.clamp(0, 1)


def scores(pixels: Tensor, truth: Tensor, perceptual: torch.nn.Module) -> list[dict]:
    """Compare four views of one clipped unit [1,3,512,512] RGB image and the matching target."""
    detail, amount = components(pixels)
    images = torch.cat([pixels, pixels - detail * amount, pixels - detail, limit_grain(pixels)])
    variants = images[:, :, 64:-64, 64:-64].clamp(0, 1).mul(255).round() / 255
    reference = truth[:, :, 64:-64, 64:-64].contiguous().expand_as(variants)
    values = measure(variants, reference, perceptual)
    values["psnr"] = -10 * (variants - reference).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    values["gradient_ratio"] = (
        variants.diff(dim=-1).square().mean((1, 2, 3)).sqrt()
        / reference.diff(dim=-1).square().mean((1, 2, 3)).clamp_min(1e-12).sqrt()
    )
    return [
        dict(name=name, **{k: float(x[i]) for k, x in values.items()})
        for i, name in enumerate(VARIANTS)
    ]


def summary(rows: list[list[dict]]) -> dict:
    result = {}
    for i, method in enumerate(VARIANTS):
        result[method] = {}
        for key in ("psnr", "gradient_ratio", "alex_lpips", "color_shift_32"):
            data = np.array([row[i][key] for row in rows])
            delta = data - np.array([row[0][key] for row in rows])
            result[method][key] = dict(
                value=float(data.mean()),
                delta=float(delta.mean()),
                se=float(delta.std(ddof=1) / len(data) ** 0.5),
                increased=int((delta > 0).sum()),
            )
    return result


@torch.inference_mode()
def run(source: str, count: int) -> dict:
    """Use the disjoint last 37 screened rows after the 512 fitting and 64 diagnostic rows."""
    if not 2 <= count <= 37:
        raise ValueError("Keep to the screened training rows")
    name = {"h3": "run_0106", "flux": "run_0115"}[source]
    decoder = TaigaDecoder.from_effort(
        source, "high", device="cpu", folder=OUTPUT / "packages" / name
    )
    if (
        not isinstance(decoder.model, Transport)
        or decoder.model.noise != 1
        or decoder.metadata["run"] != name
    ):
        raise ValueError(decoder.metadata)
    arrays = TRAINING_DATA_DIRECTORY
    source_codes = np.load(
        arrays / "taiga_4klsdb_20k" / f"{source}_000.npy", allow_pickle=False, mmap_mode="r"
    )
    rgb = np.load(arrays / "rgb_4klsdb_20k" / "000.npy", allow_pickle=False, mmap_mode="r")
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    network = build(torch.device("cpu"))
    rows = []
    for i in range(FIRST, FIRST + count):
        frames = torch.tensor(source_codes[i : i + 1], dtype=torch.bfloat16).contiguous(
            memory_format=torch.channels_last
        )
        truth = (
            torch.tensor(rgb[i : i + 1, 256:768, 256:768], dtype=torch.float32).movedim(-1, 1) / 255
        )
        noise = torch.randn(1, 32, 64, 64, generator=generator)
        output = prediction(decoder.model, frames, noise)
        rows.append(scores(output, truth, network))
    return dict(
        first=FIRST,
        count=count,
        seed=SEED,
        source=source,
        weights=name,
        network=decoder.metadata["network"],
        rows=rows,
        summary=summary(rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument("--count", type=int, default=37)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run(args.source, args.count)
    if args.write:
        output = OUTPUT / "generated" / "frequency"
        output.mkdir(exist_ok=True, parents=True)
        path = output / f"{args.source}_train_{args.count}.json"
        path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
