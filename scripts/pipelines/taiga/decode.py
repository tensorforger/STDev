"""Decode a native latent batch with a single Taiga safetensors model."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import Tensor

bundle = Path(__file__).resolve().with_name("src")
if (bundle / "stdev").is_dir():
    sys.path.insert(0, str(bundle))
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.vaes.taiga import TaigaDecoder


def load_codes(path: Path, key: str) -> Tensor:
    """Read floating [B,N,D] tokens or [B,C,h,w] or [B,C,1,h,w] grids from one file."""
    if path.suffix == ".npy":
        codes = torch.from_numpy(np.load(path, allow_pickle=False))
    elif path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as reader:
            codes = reader.get_tensor(key)
    else:
        raise ValueError("Use a .npy or .safetensors file")
    if (
        not codes.is_floating_point()
        or codes.ndim not in (3, 4, 5)
        or min(codes.shape) < 1
        or not codes.isfinite().all()
    ):
        raise ValueError("Supply a finite, floating-point image latent batch")
    return codes


def spatial_codes(model: TaigaDecoder, codes: Tensor, args: argparse.Namespace) -> Tensor:
    """Convert floating [1,N,D], [1,C,h,w] or [1,C,1,h,w] to normalized FP32 [1,C,h,w]."""
    if args.layout == "packed":
        size = tuple(args.image_size) if args.image_size else None
        return model.unpack(codes, size, on_cpu=args.offload_state)
    if args.layout == "raw":
        return model.normalize(codes, on_cpu=args.offload_state)
    return model.inputs(codes, on_cpu=args.offload_state).float()


def rgb_image(image: Tensor) -> Image.Image:
    """Convert unclipped unit-scale FP32 [1,3,H,W] to an 8-bit RGB image."""
    if not image.isfinite().all():
        raise ValueError("Decoder output contains nonfinite pixels")
    pixels = image[0].permute(1, 2, 0).clamp_(0, 1).mul_(255).round_().byte().cpu().numpy()
    return Image.fromarray(pixels)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--key", default="latents", help="Input tensor in a safetensors file")
    parser.add_argument(
        "--layout",
        choices=("raw", "normalized", "packed"),
        required=True,
        help="Raw posterior means, normalized spatial means or normalized stride-16 image tokens",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        help="RGB dimensions in pixels for a packed raster sequence",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=917, help="First seed, incremented per image")
    parser.add_argument(
        "--core", type=int, default=0, help="Tile core in output pixels, zero for full frame"
    )
    parser.add_argument("--offload-tokens", action="store_true")
    parser.add_argument(
        "--pin-tokens", action="store_true", help="Use pinned RAM for CUDA transfers"
    )
    parser.add_argument("--token-group", type=int, default=4, help="Blocks between host transfers")
    parser.add_argument(
        "--offload-state",
        action="store_true",
        help="Tile input and conditioning from CPU. A stochastic decoder uses CPU noise.",
    )
    parser.add_argument("--optimized", action="store_true", help="Use the Triton kernels on CUDA")
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Capture the optimized benchmark path once and replay it for the full-frame batch.",
    )
    parser.add_argument("--name", default="taiga_decode", help="New folder under outputs/analysis")
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("Use a new folder name without a path")
    device = torch.device(args.device)
    if args.graph and (device.type != "cuda" or args.core):
        parser.error("Use --graph with full frames on CUDA")
    if args.optimized and device.type != "cuda":
        parser.error("Use --optimized with a CUDA device")
    codes = load_codes(args.input, args.key)
    if args.layout != "packed" and (args.image_size or codes.ndim == 3):
        parser.error("Raster sequences and --image-size require --layout packed")
    if codes.ndim == 3 and not args.image_size:
        parser.error("Provide --image-size HEIGHT WIDTH for a sequence")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = TaigaDecoder(args.model, device=device, dtype=dtype)
    if args.offload_tokens or args.offload_state:
        if args.core <= 0:
            parser.error("Host offload requires a positive --core")
        if model.metadata["architecture"] == "direct" and (
            args.offload_tokens or args.pin_tokens or args.token_group != 4
        ):
            parser.error("Use --offload-state alone with direct decoders")
    elif args.pin_tokens or args.token_group != 4:
        parser.error("Use --offload-tokens or --offload-state for host transfer options")
    if args.token_group < 1 or (args.pin_tokens and device.type != "cuda"):
        parser.error("Use a positive block count and pin only with CUDA")
    if args.optimized or args.graph:
        model = model.accelerated()
    folder = ANALYSIS_OUTPUTS_DIRECTORY / args.name
    if folder.exists():
        raise FileExistsError(f"Choose another --name to preserve {folder}")
    graph = None
    for index, item in enumerate(codes.split(1)):
        means = spatial_codes(model, item, args)
        if args.graph:
            if graph is None:
                low = model.effort == "low"
                graph = model.capture(means, optimized=True, fused_context=low, fused_rgb=low)
            pixels = graph(means, seed=args.seed + index)
        else:
            pixels = model.decode(
                means,
                seed=args.seed + index,
                core=args.core,
                destination="cpu",
                offload_tokens=args.offload_tokens,
                offload_state=args.offload_state,
                pin_tokens=args.pin_tokens,
                token_group=args.token_group,
            )
        image = rgb_image(pixels)
        if index == 0:
            folder.mkdir(exist_ok=False, parents=True)
        path = folder / f"{index:04d}.png"
        image.save(path)
        print(model.source, model.effort, image.size, path, flush=True)


if __name__ == "__main__":
    main()
