"""Measure whether the initial generator field explains the extra texture after decoding."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from generated_check import PHASE, ROOT, SOURCES, SUITE, completed, difference, models, path, save
from generated_detail import compare, smooth
from generated_inputs import Scene
from generated_response import PILOTS, byte_cells


def initial(source: str, scene: Scene, seed: int) -> Tensor:
    """Repeat the first CPU draw, returning FP32 in the final spatial coordinates.

    H3 uses a [1,24,1,H/16,W/16] FP32 draw. Klein starts in packed
    [1,128,H/16,W/16] BF16. Return [1,24,H/16,W/16] or [1,32,H/8,W/8].
    """
    rng = torch.Generator(device="cpu").manual_seed(seed)
    h, w = scene.height // 16, scene.width // 16
    if source == "h3":
        return torch.randn(1, 24, 1, h, w, generator=rng, dtype=torch.float32).squeeze(2)
    if source != "flux":
        raise ValueError(source)
    packed = torch.randn(1, 128, h, w, generator=rng, dtype=torch.bfloat16)
    return functional.pixel_shuffle(packed.float(), 2)


def high_pass(values: Tensor) -> Tensor:
    """Subtract a local 3×3 average in the unpacked [1,C,h,w] spatial latent coordinates."""
    return values - functional.avg_pool2d(values, 3, 1, 1, count_include_pad=False)


def rms(values: Tensor) -> float:
    """Root mean square of an arbitrary real input tensor."""
    return float(values.float().square().mean().sqrt())


def cosine(first: Tensor, second: Tensor) -> float:
    """Uncentered cosine over matching real [1,C,h,w] fields."""
    if first.shape != second.shape:
        raise ValueError("Mismatched spatial layout")
    return float((first * second).mean()) / max(rms(first) * rms(second), 1.0e-12)


def decompose(
    source: str, scene: Scene, codes: Tensor, mean: Tensor
) -> tuple[dict, dict[str, Tensor]]:
    """Break the natural stock round-trip change into generator-aligned and residual parts.

    args:
        codes: [1,C,h,w] FP32 normalized generator draw
        mean: matching clean native posterior mean after stock decoding
    returns:
        report: per-image projection lengths and correlations
        variants: alternative normalized fields of the same shape for matched diagnostics
    """
    source_noise = initial(source, scene, scene.seed).to(codes)
    other = initial(source, scene, scene.seed + 100003).to(codes)
    other = other * (rms(source_noise) / rms(other))
    residual = codes - mean
    coefficient = (residual * source_noise).mean() / source_noise.square().mean()
    aligned = source_noise * coefficient
    rest = residual - aligned
    projected = codes - aligned
    if abs(cosine(rest, source_noise)) > 1e-5 and rms(rest) > 1e-5:
        raise ValueError("Residual retains the projected direction")
    torch.testing.assert_close(projected - rest, mean, atol=1e-6, rtol=1e-6)
    summary = dict(
        delta_rms=rms(residual),
        initial_coefficient=float((codes * source_noise).mean() / source_noise.square().mean()),
        coefficient=float(coefficient),
        projection_rms=rms(aligned),
        fraction=(rms(aligned) / max(1e-10, rms(residual))) ** 2,
        high_pass_match=cosine(high_pass(codes), high_pass(source_noise)),
        high_pass_other=cosine(high_pass(codes), high_pass(other)),
        residual_match=cosine(residual, source_noise),
        residual_other=cosine(residual, other),
    )
    return summary, dict(
        direct=codes,
        aligned=projected,
        unrelated=codes - other * coefficient,
        remainder=codes - rest,
        control=mean,
    )


@torch.inference_mode()
def measure(source: str, index: int, stage: str, decoders: dict, weights: dict) -> dict:
    """Test only generated codes, preserving the same decoder noise within a scene."""
    scene = SUITE[index]
    trial = completed(source, scene)
    if not trial or trial["device"] != "cpu":
        raise ValueError("Require the original CPU-sampled inputs")
    stock = decoders["stock"]
    decoder = decoders["high"]
    seed = 917 + index
    codes = load_file(path(source, scene), device=str(stock.device))["codes"]
    reference = stock.decode(codes.unsqueeze(2)).clamp(0, 1)
    mean = stock.encode(reference).squeeze(2)
    control = stock.decode(mean.unsqueeze(2)).clamp(0, 1)
    first, second = byte_cells(reference), byte_cells(control)
    mask = smooth(first, second)
    if not mask.any():
        raise ValueError("No common smooth cells")
    stats, variants = decompose(source, scene, codes, mean)
    if abs(stats["high_pass_match"]) < 0.20 or abs(stats["high_pass_other"]) > 0.04:
        raise ValueError("Unexpected generator draw or initial latent layout")
    folder = ROOT / "initial_noise" / stage / source / scene.name
    folder.mkdir(exist_ok=True, parents=True)
    result = dict(
        trial=trial,
        stage=stage,
        seed=seed,
        stock=weights["stock"],
        high=weights["high"],
        stats=stats,
        tests={},
    )
    for name, field in variants.items():
        if name == "direct":
            original = reference
        elif name == "control":
            original = control
        else:
            original = stock.decode(field.unsqueeze(2)).clamp(0, 1)
        image = decoder.decode(field, seed=seed).clamp(0, 1)
        if not torch.isfinite(image).all() or not torch.isfinite(original).all():
            raise ValueError("Non-finite image")
        comparison = compare(byte_cells(original), byte_cells(image), mask)
        scores = dict(
            **comparison,
            stock_change=difference(reference, original)["mae"],
            high_from_stock=difference(reference, image)["mae"],
            high_from_matching=difference(original, image)["mae"],
            stock_png=save(original, folder, name + "_stock"),
            high_png=save(image, folder, name + "_high"),
        )
        print(
            scene.name,
            name,
            *(
                f"{scores[k]:.4f}"
                for k in ("stock_edges", "smooth_edges", "stock_change", "high_from_stock")
            ),
            flush=True,
        )
        result["tests"][name] = scores
    if not math.isfinite(stats["coefficient"]):
        raise ArithmeticError("Projection failed")
    (folder / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    stage = "preview" if args.preview else "selected"
    decoders, weights = models(
        args.source,
        "cpu" if args.preview else "cuda",
        PILOTS[args.source] if args.preview else None,
    )
    rows = [measure(args.source, i, stage, decoders, weights) for i in args.indices]
    if args.write:
        target = PHASE / f"generator_noise_{stage}_{args.source}.json"
        payload = json.dumps(rows, indent=2, allow_nan=False) + "\n"
        if target.exists() and target.read_text() != payload:
            raise FileExistsError(target)
        target.write_text(payload)


if __name__ == "__main__":
    main()
