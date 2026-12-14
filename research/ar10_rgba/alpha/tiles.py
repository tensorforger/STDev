"""Check bounded tiles of real opacity codes at large and incomplete window sizes."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from codec import AlphaVAE, load_alpha

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "opaque_zero" / "tiles"


def field(height: int, width: int, device: str) -> torch.Tensor:
    """Return one deterministic [1,1,H,W] mosaic of held-out unit opacity layers."""
    data = np.load(BENCHMARK_DATA_DIRECTORY / "rgba_layers_v1" / "rgba.npy", mmap_mode="c")
    rng = np.random.default_rng(550241)
    cells = 5
    index = rng.choice(len(data), cells * cells, replace=False)
    grid = (
        torch.from_numpy(data[index, 0, :, :, 3])
        .reshape(cells, cells, 256, 256)
        .permute(0, 2, 1, 3)
    )
    plane = grid.reshape(1, 1, cells * 256, cells * 256)
    return plane[:, :, :height, :width].to(device).float() / 255


def errors(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    """[1,1,H,W] unit opacity decoded as a tile and as part of the full frame."""
    error = (actual - expected).abs().flatten()
    byte = ((actual * 255).round() - (expected * 255).round()).abs().flatten()
    return dict(
        mae=float(error.mean()),
        peak=float(error.max()),
        changed=float((byte > 0).float().mean()),
        peak_byte=int(byte.max()),
    )


def test(model: AlphaVAE, image: torch.Tensor, smoke: bool) -> dict:
    """Measure seams in a [1,1,H,W] FP32 opacity mosaic with off-grid cuts."""
    codes = model.encode(image)
    h, w = codes.shape[-2:]
    reference = model.decode(codes)
    windows = [(43, 39, 26, 34), (0, 0, 27, 42), (h - 31, w - 39, 31, 39)]
    record = {}
    for index, (top, left, height, width) in enumerate(windows):
        expected = reference[:, :, 8 * top : 8 * (top + height), 8 * left : 8 * (left + width)]
        naive = model.decode(codes[:, :, :, top : top + height, left : left + width])
        row = dict(coords=[top, left, height, width], naive=errors(naive, expected))
        for halo in (0, 32) if smoke else (0, 4, 8, 12, 16, 24, 32):
            actual = model.decode_region(codes, top, left, height, width, halo)
            assert actual.shape == expected.shape
            row[str(halo)] = errors(actual, expected)
            if halo in (0, 32):
                neutral = model.decode_region(
                    torch.zeros_like(codes), top, left, height, width, halo
                )
                assert torch.equal(neutral, torch.ones_like(expected))
        print(
            tuple(image.shape[-2:]),
            index,
            [(k, round(v["mae"], 8), v["peak_byte"]) for k, v in row.items() if k != "coords"],
            flush=True,
        )
        record[str(index)] = row
        if smoke:
            break
    return record


@torch.inference_mode()
def run(name: str, device: str, smoke: bool) -> None:
    precision = torch.float32 if device == "cpu" else torch.bfloat16
    model = load_alpha(name, device, precision)
    record = dict(
        name=name,
        weights=model.weights,
        precision=str(precision),
        device=device,
        smoke=smoke,
        cases={},
    )
    for height, width in ((1024, 1024), (1016, 1056)):
        image = field(height, width, device)
        record["cases"][str(height)] = test(model, image, smoke)
        if smoke:
            break
    OUT.mkdir(exist_ok=True, parents=True)
    tag = f"{name}-{device}" + ("-smoke" if smoke else "")
    (OUT / (tag + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        run(name, args.device, args.smoke)


if __name__ == "__main__":
    main()
