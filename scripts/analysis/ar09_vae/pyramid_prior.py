"""Check the initial color pyramid analytically and measure how much survives VAE optimization."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from teacher_context import INDICES, center, load, measure, training_images

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "pyramid_prior"
RUNS = RESEARCH_DIRECTORY / "ar09_vae" / "runs"


def restore(features: torch.Tensor, sharp: bool) -> torch.Tensor:
    """Upsample CPU float [B,C,H,W] features twice in each dimension using zero extension."""
    if not sharp:
        padded = functional.pad(features, (1, 1, 1, 1))
        return functional.interpolate(
            padded, scale_factor=2.0, mode="bilinear", align_corners=False
        )[:, :, 2:-2, 2:-2]

    def up(x: torch.Tensor) -> torch.Tensor:
        """Local three-tap synthesis doubling the last dimension of [B,C,H,W] real tensors."""
        padded = functional.pad(x, (1, 1))
        delta = (padded[..., 2:] - padded[..., :-2]) / 8
        center = (30 * x + padded[..., 2:] + padded[..., :-2]) / 32
        return torch.stack((center - delta, center + delta), -1).flatten(-2)

    return up(up(features).transpose(-1, -2)).transpose(-1, -2)


def analytical(image: torch.Tensor) -> torch.Tensor:
    """CPU fp32 RGB [B,3,H,W] in [-1,1] to reference projection [B,24,H/8,W/8]."""
    r, g, b = image.chunk(3, dim=1)
    y = functional.avg_pool2d((r + 2 * g + b) / 4, 2)
    orange = functional.avg_pool2d((r - b) * 0.5, 4)
    green = functional.avg_pool2d((2 * g - r - b) / 4, 4)
    pooled = torch.cat((functional.pixel_unshuffle(y, 2), orange, green), 1)
    return functional.pixel_unshuffle(pooled, 2) * 2


def synthesis(projected: torch.Tensor, sharp: bool) -> torch.Tensor:
    """Projected [B,24,h,w] codes to unclamped [B,3,8h,8w] RGB centered around zero."""
    restored = functional.pixel_shuffle(projected / 2, 2)
    y = functional.pixel_shuffle(restored[:, :4], 2)
    orange, green = restore(restored[:, 4:], sharp).chunk(2, dim=1)
    return restore(torch.cat((y + orange - green, y + green, y - orange - green), 1), sharp)


def linear(codes: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fit a 1×1 affine projection of [16,C,h,w] onto [16,24,h,w] using only the eight even rows."""

    def rows(x: torch.Tensor) -> torch.Tensor:
        """Reshape [B,C,H,W] to [BHW,C] in raster order."""
        return x.movedim(1, -1).reshape(-1, x.shape[1])

    design = rows(codes[::2])
    goal = rows(target[::2])
    x = design - design.mean(0)
    y = goal - goal.mean(0)
    weight = torch.linalg.solve(
        x.T @ x / len(x) + torch.eye(x.shape[1], dtype=x.dtype) * 1e-6, x.T @ y / len(x)
    )
    return functional.conv2d(
        codes[1::2], weight.T[:, :, None, None], goal.mean(0) - design.mean(0) @ weight
    )


def quality(codes: torch.Tensor, goal: torch.Tensor, pixels: torch.Tensor, sharp: bool) -> dict:
    """Compare two [8,24,h,w] tensors and reconstruct [8,3,8h,8w] RGB using the fixed synthesis."""
    difference = codes - goal
    output = synthesis(codes, sharp)
    mse = ((output.clamp(-1, 1) - pixels) * 0.5).square().mean((1, 2, 3))
    scores = dict(
        psnr=float((-10 * mse.log10()).mean()), error=float(difference.square().mean().sqrt())
    )
    for name, region in [("luma", slice(0, 16)), ("chroma", slice(16, 24))]:
        a = goal[:, region]
        b = codes[:, region]
        scores[name] = float(
            1 - (a - b).square().sum() / (a - a.mean((0, 2, 3), keepdim=True)).square().sum()
        )
        a = a - a.mean(1, keepdim=True) if name == "luma" else a
        b = b - b.mean(1, keepdim=True) if name == "luma" else b
        if name == "luma":
            scores["contrast"] = float(1 - (a - b).square().sum() / a.square().sum())
    return scores


@torch.inference_mode()
def analyze(name: str, sharp: bool) -> dict:
    run = load_run(RUNS / f"run_{'0121' if sharp else '0120'}.py")
    module = sys.modules[type(run).__module__]
    model_data = (RUNS / f"run_{name}.py").read_text()
    seed = int(next(t for t in model_data.splitlines() if t.startswith("SEED = ")).split()[-1])
    torch.manual_seed(seed)
    architecture = run.build()
    module.initialize_pyramid(architecture, "both", seed, sharp)
    architecture.eval().to(memory_format=torch.channels_last)
    pixels = center(training_images(), 256)
    direct = analytical(pixels)
    basis = module.mix(32, 24, torch.Generator().manual_seed(seed + 4010))
    mean = architecture.posterior(pixels)[0]
    projected = functional.conv2d(mean, basis.T[:, :, None, None])
    torch.testing.assert_close(projected, direct, atol=6e-6, rtol=0)
    image = synthesis(direct, sharp)
    predicted = architecture.reconstruct(mean)
    torch.testing.assert_close(predicted, image, atol=6e-6, rtol=0)
    measure(name, False)
    learned = load(name, 256)
    actual = functional.conv2d(learned, basis.double().T[:, :, None, None])
    ref = direct.double()
    result = dict(
        name=name,
        indices=INDICES.tolist(),
        sharp=sharp,
        initialized="def initialize_pyramid(" in model_data,
        max_encoder_error=float((projected - direct).abs().max()),
        max_decoder_error=float((image - predicted).abs().max()),
    )
    for key, code in [
        ("ideal", ref[1::2]),
        ("retained", actual[1::2]),
        ("fit_24", linear(actual, ref)),
        ("fit_32", linear(learned, ref)),
    ]:
        result[key] = quality(code, ref[1::2], pixels[1::2].double(), sharp)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for name in args.models:
        code = (RUNS / f"run_{name}.py").read_text()
        sharp = ", SEED, True)" in code
        destination = OUTPUT / f"{name}.json"
        if args.report_only:
            result = json.loads(destination.read_text())
        else:
            result = analyze(name, sharp)
            destination.write_text(json.dumps(result, indent=2, allow_nan=False))
        for key in ("ideal", "retained", "fit_24", "fit_32"):
            print(
                name,
                key,
                *[round(result[key][field], 4) for field in ("psnr", "luma", "chroma", "contrast")],
                flush=True,
            )


if __name__ == "__main__":
    main()
