"""Replay paired public chains on the 256 strictly registered 2048² photographic targets."""

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional
from torchmetrics.image.fid import FrechetInceptionDistance

from stdev.benchmark.fid import split_into_patches
from stdev.benchmark.image_quality import FID_PATCH_SIZE, save_image
from stdev.paths import BENCHMARK_DATA_DIRECTORY, MODELS_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_texture import contrast
from paired import Distribution, difference, score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment import COMMIT, HOLDOUT, OUTPUT, RELEASE, PublicPipe, filename, public, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ar12_taiga"))
from confirm import texture, texture_summary
from full_reference import build, measure

REFERENCE = BENCHMARK_DATA_DIRECTORY / "recursive_detail_4klsdb"
ROOT = OUTPUT / "detail"
COUNT = 256
DIGEST = "27d6c3d6561333ef3d293633e053c28577fefe03618353e9d424453c7394234b"
EXAMPLES = (0, 43, 126, 220)


def data() -> tuple[np.ndarray, list[int]]:
    """Verify the holdout targets, original row numbers and separation from training payloads."""
    path = filename(REFERENCE, "detail", 2048)
    pixels = np.load(path, mmap_mode="c")
    info = json.loads(path.with_suffix(".json").read_text())
    original = json.loads((HOLDOUT / "manifest.json").read_text())["entries"]
    training_view = TRAINING_DATA_DIRECTORY / "recursive_mix/detail_2048.json"
    targets = {row["source_sha256"] for row in info["rows"]}
    if training_view.exists():
        used = {row["source_sha256"] for row in json.loads(training_view.read_text())["rows"]}
        if targets & used:
            raise ValueError("Overlapping source payloads")
    if (
        info["training"]
        or info["sha256"] != DIGEST
        or hashlib.sha256(pixels).hexdigest() != DIGEST
        or pixels.shape != (COUNT, 2048, 2048, 3)
        or len(targets) != COUNT
    ):
        raise ValueError(path)
    ids = [r["row"] for r in info["rows"]]
    if ids != sorted(set(ids)) or any(
        original[r["row"]]["source_sha256"] != r["source_sha256"] for r in info["rows"]
    ):
        raise ValueError("Holdout row mismatch")
    return pixels, ids


def features(image: Tensor, network: nn.Module) -> Tensor:
    """Extract [1,64,2048] ordered features of [1,3,2048,2048] CUDA byte RGB at native scale."""
    patches = split_into_patches(image, FID_PATCH_SIZE)
    values = network(patches).float()
    if values.shape != (64, 2048) or not torch.isfinite(values).all():
        raise ValueError(values.shape)
    return values.view(1, 64, 2048).cpu()


def details(image: Tensor, reference: Tensor) -> dict[str, Tensor]:
    """Compare the actual and predicted 2× high-frequency residuals of unit BCHW RGB, returning [B]."""
    frames = torch.cat((image, reference))
    smooth = functional.avg_pool2d(frames, 2)
    high = frames - functional.interpolate(smooth, scale_factor=2, mode="nearest")
    first, second = high.flatten(1).chunk(2)
    actual, expected = first.norm(dim=1), second.norm(dim=1)
    return dict(
        detail_cosine=(first * second).sum(1) / (actual * expected).clamp_min(1e-8),
        detail_ratio=actual / expected.clamp_min(1e-8),
        detail_error=(first - second).square().mean(1).sqrt() * 255,
    )


def prepare(truth: np.ndarray, network: nn.Module, path: Path) -> None:
    """Keep the identical 16,384 real patches for every candidate."""
    if path.exists():
        return
    values = []
    for i, target in enumerate(truth):
        image = torch.from_numpy(target).permute(2, 0, 1).cuda()[None]
        values.append(features(image, network))
        if i in EXAMPLES:
            save_image(image[0].float() / 255, ROOT / "real" / f"{i:04d}.png")
    pending = path.with_suffix(".pending")
    save_file({"features": torch.cat(values).numpy()}, pending, metadata={"sha256": DIGEST})
    pending.replace(path)
    print(path, len(values), flush=True)


def replay(
    spec: str,
    args: argparse.Namespace,
    truth: np.ndarray,
    ids: list[int],
    network: nn.Module,
    metric: nn.Module,
    real: Distribution | None,
) -> None:
    """Use the pinned public CPU sampler and a single full-frame decode after the last enlargement."""
    source, size, scale, variant = spec.split(":")
    factor = int(scale)
    if (
        source not in ("flux2", "h3image", "wan21")
        or factor not in (2, 4, 8, 16)
        or variant not in ("control", "native", "upscaler")
    ):
        raise ValueError(spec)
    pipe = PublicPipe(source, int(size), 1, factor, variant, args.release)
    codes = np.load(filename(HOLDOUT, source, 2048 // factor), mmap_mode="c")
    folder = ROOT / args.label
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (spec.replace(":", "_") + ".json")
    identity = dict(
        spec=spec,
        files=pipe.files,
        sha256=DIGEST,
        runtime=COMMIT,
        count=COUNT,
        seed=917,
        hff=-1,
        guidance=1,
        row_ids=ids,
        inputs=hashlib.sha256(codes[ids]).hexdigest(),
    )
    if not args.smoke and path.exists():
        if (
            json.loads(path.read_text())["identity"] != identity
            or not path.with_suffix(".safetensors").exists()
        ):
            raise ValueError(path)
        return
    rows = []
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for position, row in enumerate(ids[:2] if args.smoke else ids):
        target = torch.from_numpy(truth[position]).cuda().permute(2, 0, 1)[None].float() / 255
        observation = public(source, torch.from_numpy(codes[row : row + 1]))
        result = pipe.decode(pipe.latents(observation, row))
        if result.shape != target.shape or not torch.isfinite(result).all():
            raise ValueError((spec, row, result.shape))
        rounded = result.clamp(0, 1).mul(255).round().byte()
        prediction = rounded.float() / 255
        error = prediction - target
        values = dict(
            features=features(rounded, network),
            psnr=-10 * error.square().mean((1, 2, 3)).clamp_min(1e-12).log10(),
            bias=error.mean((2, 3)).abs().mean(1) * 255,
            **measure(prediction, target, metric),
            **texture(prediction, target),
            **details(prediction, target),
            **contrast(rounded, target * 255),
        )
        rows.append({k: v.cpu() for k, v in values.items()})
        if position in EXAMPLES and not args.smoke:
            save_image(prediction[0], path.with_suffix("") / f"{position:04d}.png")
    peak = torch.cuda.max_memory_allocated() / 2**30
    arrays = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    if any(not torch.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError(spec)
    scores = {
        k: float(v.double().mean()) for k, v in arrays.items() if v.ndim == 1 and k != "flat_pixels"
    }
    scores.update(texture_summary(arrays))
    if args.smoke:
        print("Smoke", spec, peak, scores, flush=True)
        return
    value, impact = score(real, Distribution.from_samples(arrays["features"].numpy()))
    scores["patch_fid"] = value
    saved = {k: v.numpy().astype(np.float64) for k, v in arrays.items() if v.ndim == 1}
    saved.update(influence=impact, patch_fid=np.asarray([value]))
    pending = path.with_suffix(".pending")
    save_file(saved, pending)
    pending.replace(path.with_suffix(".safetensors"))
    write(
        path, dict(identity=identity, peak_gib=peak, seconds=time.monotonic() - started, **scores)
    )
    print(spec, scores, peak, flush=True)


def compare(spec: str, label: str) -> dict:
    """Pair both models by source observations, image, sampler draws and public codec."""
    source, size, factor, variant = spec.split(":")
    if variant != "upscaler":
        raise ValueError("Compare an upscaler with its matching control")
    files = [
        ROOT / folder / f"{source}_{size}_{factor}_{k}.json"
        for folder, k in (("reference", "control"), (label, variant))
    ]
    before, after = [json.loads(p.read_text()) for p in files]
    a, b = before["identity"], after["identity"]
    fixed = {k: v for k, v in a["files"].items() if k != "upscaler"}
    if (
        fixed != {k: v for k, v in b["files"].items() if k != "upscaler"}
        or a["files"]["upscaler"] == b["files"]["upscaler"]
    ):
        raise ValueError("Expected an upscaler-only change")
    if (
        any(a[k] != b[k] for k in a if k not in ("spec", "files"))
        or b["spec"] != spec
        or a["spec"] != spec.replace("upscaler", "control")
    ):
        raise ValueError("Mismatched 2048² comparison")
    values = [load_file(p.with_suffix(".safetensors")) for p in files]
    delta = difference(*values)
    if abs(after["patch_fid"] - before["patch_fid"] - delta["patch_fid_delta"]) > 1e-6:
        raise ValueError(files)
    keys = (
        "patch_fid",
        "psnr",
        "alex_lpips",
        "bias",
        "detail_cosine",
        "detail_ratio",
        "detail_error",
        "phase_rms_levels",
        "color_shift_32",
        *(key for key in before if key.startswith("texture_")),
    )
    return dict(
        spec=spec,
        count=COUNT,
        label=label,
        stock={k: before[k] for k in keys},
        recursive={k: after[k] for k in keys},
        delta=delta,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--label", default="final")
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.summary:
        rows = [compare(spec, args.label) for spec in args.cases]
        print(
            "| Source | Stock | Recursive | Δ ± SE | Δ dB | Δ LPIPS | Detail agreement | Detail ratio |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for item in rows:
            a, b, d = item["stock"], item["recursive"], item["delta"]
            print(
                f"| {item['spec']} | {a['patch_fid']:.3f} | {b['patch_fid']:.3f} | "
                f"{d['patch_fid_delta']:+.3f} ± {d['patch_fid_local_se']:.3f} | "
                f"{d['psnr_delta']:+.3f} | {d['alex_lpips_delta']:+.5f} | "
                f"{a['detail_cosine']:.3f} → {b['detail_cosine']:.3f} | "
                f"{a['detail_ratio']:.3f} → {b['detail_ratio']:.3f} |"
            )
        write(args.summary, rows)
        return
    if not args.prepare and not args.cases:
        parser.error("Supply --prepare or --cases")
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    ROOT.mkdir(exist_ok=True, parents=True)
    truth, ids = data()
    network = (
        FrechetInceptionDistance(feature=2048, reset_real_features=False).inception.cuda().eval()
    )
    path = ROOT / "real.safetensors"
    if args.prepare:
        prepare(truth, network, path)
    if args.cases:
        real = None if args.smoke else Distribution.from_samples(load_file(path)["features"])
        metric = build(torch.device("cuda"))
        for spec in args.cases:
            replay(spec, args, truth, ids, network, metric, real)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
