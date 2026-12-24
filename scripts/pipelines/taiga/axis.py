"""Compare exported Taiga decoders with one frozen native VAE on Axis v1 1k."""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
)
from stdev.pipelines.taiga.direct import LatentSpace
from stdev.pipelines.taiga.replay import CudaDecoder
from stdev.vaes.taiga import SOURCES, read_metadata
from stdev.vaes.vae import VAE

SCRIPTS = REPOSITORY_ROOT / "scripts"
sys.path[:0] = [
    str(RESEARCH_DIRECTORY / "ar12_taiga"),
    str(SCRIPTS / "analysis" / "ar12_taiga"),
    str(SCRIPTS / "benchmarks"),
    str(SCRIPTS / "data"),
]
from benchmark import (
    AXIS,
    DIGEST,
    Decoder,
    ImageBenchmarkSet,
    build_fid_evaluator,
    evaluate,
    timing,
    write,
)
from confirm import choose
from encode_ar12 import encode
from references import split
from vae_roundtrip import VAES

REGISTERED = {"flux2": "flux", "minimax_h3_image": "h3"}


def geometry(package: Path) -> LatentSpace:
    """Use only stored normalized coordinates and reject unknown geometry."""
    info = read_metadata(package)
    if "space" in info:
        return LatentSpace(**info["space"])
    return LatentSpace(info["source"], *SOURCES[info["source"]])


def validate(vae: str, packages: list[Path], name: str | None) -> LatentSpace:
    """Require identical input layouts for the baseline and every candidate."""
    spaces = {geometry(package) for package in packages}
    if len(spaces) != 1 or len(set(package.stem for package in packages)) != len(packages):
        raise ValueError("Use distinct package names with the same native coordinate system")
    space = spaces.pop()
    if space.name != (name or REGISTERED.get(vae, vae)):
        raise ValueError(f"Expected the native space of {vae}, received {space.name}")
    if space.name in SOURCES and REGISTERED.get(vae) != space.name:
        raise ValueError("Use the original registered encoder for H3 and FLUX.2")
    if vae in REGISTERED and space.name != REGISTERED[vae]:
        raise ValueError("Do not rename a registered space")
    return space


class Native:
    """A clean image posterior and its stock decoder, also for single-frame wrappers."""

    axis = True

    def __init__(self, model: VAE, space: LatentSpace, batch: int) -> None:
        if model.pixel_channels != 3 or (model.latent_channels, model.spatial_compression) != (
            space.channels,
            space.stride,
        ):
            raise ValueError(f"Incompatible native wrapper for {space}")
        self.name = space.name
        self.model = model.eval().requires_grad_(False)
        self.batch = batch

    def __call__(self, pixels: Tensor) -> Tensor:
        """Unit RGB [B,3,H,W] to normalized FP32 means [B,C,h,w] on the wrapper device."""
        frames = pixels.unsqueeze(2) if self.model.is_video else pixels
        result = torch.cat([self.model.encode(x) for x in frames.split(self.batch)])
        if result.shape[2] != 1 or result.dtype != torch.float32 or not result.isfinite().all():
            raise ValueError("Expected finite FP32 means with one frame per image")
        return result.squeeze(2)

    def decode(self, codes: Tensor) -> Tensor:
        """Normalized [B,C,h,w] means to unclamped unit RGB [B,3,H,W] on the wrapper device."""
        pixels = self.model.decode(codes.unsqueeze(2))
        return pixels.squeeze(2) if self.model.is_video else pixels


def validate_cache(path: Path, space: LatentSpace) -> Tensor:
    """Check the original RGB digest and return complete CPU FP32 means [1000,C,h,w]."""
    record = json.loads(path.with_suffix(".json").read_text())
    extent = 1024 // space.stride
    expected = [1000, space.channels, extent, extent]
    if record["sha256"] != DIGEST or record["outputs"] != expected or record["dtype"] != "float32":
        raise ValueError(f"Wrong target order, shape or precision for {path}")
    data = np.load(path, mmap_mode="c", allow_pickle=False)
    if list(data.shape) != expected or data.dtype != np.float32:
        raise ValueError(path)
    return torch.from_numpy(data)


def inputs(vae: str, native: Native, space: LatentSpace, smoke: bool) -> Tensor:
    """Encode once in Axis order or reuse the CPU FP32 normalized means [N,C,h,w]."""
    path = AXIS / (REGISTERED.get(vae, f"native_{vae}") + ".npy")
    rgb = AXIS / "rgb.npy"
    data = np.load(rgb, mmap_mode="r", allow_pickle=False)
    if data.shape != (1000, 1024, 1024, 3) or hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Expected the original 1,000 Axis targets")
    if not path.is_file():
        if smoke:
            pixels = torch.tensor(data[:8], device=native.model.device)
            return native(pixels.permute(0, 3, 1, 2).float() / 255).cpu()
        encode(native, rgb, path, 1000)
    codes = validate_cache(path, space)
    return codes[:8] if smoke else codes


def stock(native: Native, codes: Tensor, graph: bool) -> tuple[Decoder, dict]:
    """Prepare stock inference and validate its graph on CPU-supplied [N,C,h,w] means."""
    if not graph:
        return split(native.decode, native.batch), dict(graph=False)
    replay = CudaDecoder(native.decode, codes[:1].cuda())
    for row in codes[1:4].split(1):
        item = row.cuda()
        torch.testing.assert_close(replay(item), native.decode(item), atol=1e-5, rtol=1e-5)
    return split(replay, 1), dict(graph=True, graph_pool_mib=replay.pool_bytes / 2**20)


def measure(decode: Decoder, codes: Tensor, destination: Path, info: dict, smoke: bool) -> dict:
    """Score [N,C,h,w] CPU normalized means using the AR12 timer, RGB rounding and FID cache."""
    destination.mkdir(parents=True, exist_ok=smoke)
    info.update(timing(decode, codes, smoke))
    evaluator = None
    if not smoke:
        evaluator = build_fid_evaluator(
            ImageBenchmarkSet(AXIS, ()), BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024
        )
    info.update(evaluate(decode, codes, destination, smoke, evaluator))
    write(destination / "metrics.json", info)
    print(
        info["name"],
        {key: info.get(key) for key in ("patch_fid", "fid", "psnr", "latency_ms")},
        flush=True,
    )
    return info


def compare(rows: list[dict]) -> list[dict]:
    """Derive quality and speed differences from a common reference."""
    first = rows[0]
    return [
        dict(
            name=row["name"],
            psnr=row["psnr"],
            patch_fid=row["patch_fid"],
            latency_ms=row["latency_ms"],
            speedup=first["latency_ms"] / row["latency_ms"],
            patch_fid_delta=row["patch_fid"] - first["patch_fid"],
            psnr_delta=row["psnr"] - first["psnr"],
        )
        for row in rows
    ]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae", choices=sorted(VAES), required=True)
    parser.add_argument("--source", help="Explicit package source tag for a custom latent space")
    parser.add_argument("--packages", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--name", required=True, help="New comparison name below outputs/benchmarks"
    )
    parser.add_argument("--mode", choices=("eager", "graph", "optimized"), default="eager")
    parser.add_argument(
        "--fused-preview", action="store_true", help="Use packed context and RGB on Low"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, digits, hyphens and underscores in the name")
    if args.fused_preview and args.mode != "optimized":
        parser.error("Use optimized graph mode for fused previews")
    space = validate(args.vae, args.packages, args.source)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.manual_seed(917)
    base = DEV_DIRECTORY if args.smoke else BENCHMARK_OUTPUTS_DIRECTORY
    target = base / AXIS.name / "taiga_comparison" / args.name
    if not args.smoke and target.exists():
        raise FileExistsError(target)
    entry = VAES[args.vae]
    native = Native(entry.load(), space, entry.batch_size)
    codes = inputs(args.vae, native, space, args.smoke)
    graph = args.mode != "eager"
    common = dict(
        source=space.name,
        vae=args.vae,
        dataset=AXIS.name,
        sha256_rgb=DIGEST,
        count=len(codes),
        seed=917,
        hff=None,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    decode, details = stock(native, codes, graph)
    rows = [
        measure(
            decode,
            codes,
            target / "stock",
            common | details | dict(name="stock", weights=entry.label),
            args.smoke,
        )
    ]
    del native, decode
    for index, package in enumerate(args.packages, 1):
        gc.collect()
        torch.cuda.empty_cache()
        low = args.fused_preview and read_metadata(package)["effort"] == "low"
        options = argparse.Namespace(
            package=package,
            graph=graph,
            fuse_preview=False,
            optimized=args.mode == "optimized",
            fused_context=low,
            fused_rgb=low,
        )
        name, source, decode, configuration = choose(options)
        if source != space.name:
            raise ValueError(package)
        current = common | configuration | dict(name=name)
        rows.append(measure(decode, codes, target / f"candidate_{index:02d}", current, args.smoke))
        del decode
    if not args.smoke:
        summary = compare(rows)
        write(target / "comparison.json", dict(**common, mode=args.mode, results=summary))
        print(json.dumps(summary, indent=2))
    print("Smoke complete" if args.smoke else "Complete", target)


if __name__ == "__main__":
    main()
