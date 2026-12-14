"""Verify opaque zero padding, including mixed batches, awkward shapes and real held-out inputs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
from codec import RGBVAE, AlphaVAE, load_alpha, padded_rgb

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "opaque_zero"
SHAPES = ((1, 64, 64), (3, 72, 136), (2, 128, 128), (5, 256, 256), (1, 256, 320))
LARGE = ((64, 128, 128), (1, 512, 512), (1, 1024, 1024), (1, 1080, 1920))


def exact(x: torch.Tensor) -> None:
    """Require every element of an arbitrary [N,...] residual to equal zero."""
    if bool(torch.count_nonzero(x)):
        raise AssertionError((tuple(x.shape), int(x.count_nonzero()), float(x.abs().max())))


def test_shape(
    model: AlphaVAE, shape: tuple[int, int, int], device: str, rgb: RGBVAE | None
) -> dict:
    b, h, w = shape
    plane = torch.ones(b, 1, h, w, device=device)
    anchor = model.prepare(b, h, w)
    z = model.encode(plane)
    assert z.shape == (b, model.latent_channels, 1, h // 8, w // 8)
    exact(z)
    restored = model.decode(torch.zeros_like(z))
    exact(1 - restored)
    if b > 1:
        plane[1::2].uniform_()
        mixture = model.encode(plane)
        exact(mixture[::2])
        exact(1 - model.decode(mixture)[::2])
    if rgb is not None:
        color = torch.rand(b, 3, h, w, device=device)
        codes = rgb.encode(color)
        packed = padded_rgb(codes, model.latent_channels)
        exact(codes - packed[:, :32])
        exact(z - packed[:, 32:])
        exact(1 - model.decode(packed[:, 32:]))
        exact(rgb.decode(codes) - rgb.decode(packed[:, :32]))
    return dict(
        shape=list(shape),
        input_nonzero=0,
        output_error=0,
        template_range=float((anchor.offset.amax((2, 3)) - anchor.offset.amin((2, 3))).max()),
        template_rms=float(anchor.offset.square().mean().sqrt()),
        legacy_leak=float(1 - anchor.white.mean()),
        legacy_worst=float(1 - anchor.white.min()),
    )


def real(model: AlphaVAE, device: str) -> dict:
    data = np.load(BENCHMARK_DATA_DIRECTORY / "rgba_layers_v1" / "rgba.npy", mmap_mode="c")
    selected = np.array([2, 96, 266, 258, 1024, 1520, 1666, 1655])
    x = torch.from_numpy(data[selected, 0, :, :, 3]).to(device).unsqueeze(1).float() / 255
    z, v = model.posterior(x)
    mean, variance = model.legacy_encode(x)
    exact(variance - v)
    dtype = next(model.model.parameters()).dtype
    restored = model.recover(z.unsqueeze(2)).to(dtype)
    baseline = model.legacy_decode(mean)
    before = model.legacy_decode(restored)
    after = model.decode(z.unsqueeze(2))
    changes = dict(
        changed_coordinates=int((mean != restored).sum()),
        code_maximum=float((mean - restored).abs().max()),
        changed_pixels=int(((baseline * 255).round() != (before * 255).round()).sum()),
        before_correction=float((baseline - before).abs().max()),
        after_correction=float((baseline - after).abs().mean()),
        mae_before=float((baseline - x).abs().mean()),
        mae_after=float((after - x).abs().mean()),
    )
    torch.testing.assert_close(mean, restored.float(), rtol=0, atol=2e-6)
    if changes["changed_coordinates"] == 0:
        exact(baseline - before)
    if dtype == torch.float32:
        assert changes["before_correction"] < 1e-4
    return changes


@torch.inference_mode()
def measure(names: list[str], device: str, large: bool, calibration: str, replicate: bool) -> None:
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    torch.manual_seed(278601)
    rgb = RGBVAE().to(device=device, dtype=dtype, memory_format=torch.channels_last)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in names:
        model = load_alpha(name, device, dtype, calibration)
        with (research_run_directory("ar10_rgba", "run_" + name) / "checkpoints" / "model.pt").open(
            "rb"
        ) as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == model.weights
        if replicate:
            model.replicate_edges()
        checks = []
        for shape in SHAPES + (LARGE if large else ()):
            point = test_shape(model, shape, device, rgb if shape == SHAPES[1] else None)
            checks.append(point)
            print(
                name,
                shape,
                point["input_nonzero"],
                point["output_error"],
                round(point["legacy_worst"], 6),
                flush=True,
            )
        other = real(model, device)
        print(name, other, flush=True)
        model.clear_cache()
        assert len(model._templates) == 0
        record = dict(
            name=name,
            weights=model.weights,
            device=device,
            precision=str(dtype),
            calibration=calibration,
            replicate=replicate,
            checks=checks,
            real=other,
        )
        tag = ("-large" if large else "") + ("-replicate" if replicate else "")
        (OUT / f"{name}-{calibration}-{device}{tag}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
        del model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--calibration", choices=("white", "both", "taper"), default="white")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(10 if args.device == "cpu" else 4)
    measure(args.names, args.device, args.large, args.calibration, args.replicate)


if __name__ == "__main__":
    main()
