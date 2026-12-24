"""Reconstruct the 16 large photo controls with the native image decoders at full resolution."""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.weights import weight_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_uhd import COUNT, DIRECTORY, OUTPUT, PHASE, Render, accuracy, execute
from large_frames import UHD


def native(source: str) -> Render:
    """Use the native H3 tile implementation and the FLUX.2 stock full-frame path."""
    if source == "h3":
        from stdev.vaes.minimax_h3_image_vae import MiniMaxH3ImageVAE

        vae = MiniMaxH3ImageVAE(str(weight_path("h3_vae").parent), dtype=torch.bfloat16)
        del vae.model.encoder, vae.model.quant_conv
        vae.eval().requires_grad_(False)

        def decode(codes: Tensor) -> Tensor:
            """[1,24,h,w] normalized mean to [1,3,16h,16w] unclamped unit RGB."""
            return vae.decode(codes[:, :, None])
    elif source == "flux":
        sys.path.insert(0, str(PHASE))
        from references import flux_decoder

        decode = flux_decoder("flux2_vae")
    else:
        raise ValueError(source)

    def render(codes: Tensor, core: int) -> Tensor:
        """[1,C,h,w] normalized CUDA means to CPU [1,3,H,W] in the nominal unit range."""
        if core:
            raise ValueError("Use the native decoder geometry")
        return decode(codes).cpu()

    return render


def load(source: str, index: int, item: dict) -> tuple[Tensor, Tensor]:
    """Read paired FP32 normalized means [1,C,h,w] and [1,3,H,W] unit RGB on CPU."""
    path = item["path"]
    target = np.load(DIRECTORY / path, allow_pickle=False)
    latents = np.load(DIRECTORY / path.replace("rgb_", source + "_"), allow_pickle=False)
    height, width = item["height"], item["width"]
    channels, stride = (24, 16) if source == "h3" else (32, 8)
    if (
        tuple(sorted((height, width))) != UHD
        or target.shape != (1, height, width, 3)
        or target.dtype != np.uint8
        or hashlib.sha256(target).hexdigest() != item["sha256"]
        or latents.shape != (1, channels, height // stride, width // stride)
        or latents.dtype != np.float32
        or not np.isfinite(latents).all()
    ):
        raise ValueError((source, index, path))
    return torch.from_numpy(latents), torch.from_numpy(target).permute(0, 3, 1, 2).float() / 255


@torch.inference_mode()
def benchmark(source: str, check: bool) -> None:
    path = OUTPUT / f"native_{source}.json"
    if path.exists() and not check:
        raise FileExistsError(path)
    raw = (DIRECTORY / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if len(manifest) != COUNT or COUNT != 16:
        raise ValueError(len(manifest))
    if not check:
        before = torch.cuda.memory_allocated()
        renderer = native(source)
        weights = (torch.cuda.memory_allocated() - before) / 2**20
    indices = [i + offset for i in range(COUNT // 2) for offset in (0, COUNT // 2)]
    results = []
    shapes = set()
    for index in indices:
        means, truth = load(source, index, manifest[index])
        size = tuple(truth.shape[-2:])
        if check:
            shapes.add(size)
            continue
        codes = means.cuda()
        if size not in shapes:
            renderer(codes, 0)
            shapes.add(size)
        rgb, timing = execute(renderer, codes, 0)
        if rgb.shape != truth.shape or not rgb.isfinite().all():
            raise ValueError((source, index, rgb.shape))
        row = dict(index=index, **timing, **accuracy(rgb, truth))
        results.append(row)
        print(
            source,
            index,
            round(row["psnr"], 4),
            round(row["latency_ms"], 1),
            round(row["allocated_mib"], 1),
            flush=True,
        )
        del codes, rgb
    if shapes != {UHD, UHD[::-1]}:
        raise ValueError(shapes)
    if check:
        print(source, len(indices), sorted(shapes), "paired inputs checked", flush=True)
        return
    summary = {}
    for key in ("psnr", "bias", "latency_ms", "allocated_mib", "workspace_mib"):
        combine = (
            statistics.median
            if key == "latency_ms"
            else max
            if key.endswith("_mib")
            else statistics.mean
        )
        summary[key] = combine(item[key] for item in results)
    document = dict(
        source=source,
        reference=source + "_stock",
        precision="bfloat16",
        count=COUNT,
        manifest=hashlib.sha256(raw).hexdigest(),
        hff=None,
        gpu=torch.cuda.get_device_name(),
        mode="native tiles" if source == "h3" else "full frame",
        device="cpu",
        weights_mib=weights,
        summary=summary,
        rows=results,
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
    print(source, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="+", choices=["h3", "flux"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5)
    for name in args.source:
        benchmark(name, args.check)
