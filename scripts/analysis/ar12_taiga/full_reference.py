"""Compare each decoded image with its source using the repository's VAE roundtrip metrics."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.benchmark.image_quality import QUALITY_BATCH_SIZE
from stdev.benchmark.metrics import ciede2000, rgb_to_lab
from stdev.paths import MODELS_DIRECTORY

FIELDS = ("alex_lpips", "color_shift_32")


def measure(prediction: Tensor, truth: Tensor, network: nn.Module) -> dict[str, Tensor]:
    """Full-frame AlexNet LPIPS and CIEDE2000 on corresponding block means.

    args:
        prediction: [B,3,H,W] clamped and byte-rounded sRGB, float32 in [0,1]
        truth: [B,3,H,W] aligned sRGB targets, float32 in [0,1]
        network: frozen TorchMetrics AlexNet LPIPS on the same device
    returns:
        alex_lpips, color_shift_32: per-image distances [B], lower is better
    """
    if prediction.shape != truth.shape or truth.ndim != 4 or truth.shape[1] != 3:
        raise ValueError("Require matching NCHW RGB images")
    if any(n % 32 for n in truth.shape[-2:]):
        raise ValueError("Use complete 32-pixel blocks")
    features = torch.cat(
        [
            network(a, b, normalize=True).flatten()
            for a, b in zip(prediction.split(2), truth.split(2), strict=True)
        ]
    )
    predicted, original = [
        rgb_to_lab(functional.avg_pool2d(field.double(), 32)) for field in (prediction, truth)
    ]
    difference = ciede2000(predicted, original).mean((1, 2))
    return dict(alex_lpips=features, color_shift_32=difference)


def build(device: torch.device) -> nn.Module:
    """Load the same frozen AlexNet distance as the VAE roundtrip script."""
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    return _LPIPS(net="alex").eval().requires_grad_(False).to(device)


def partition(index: int, count: int) -> tuple[int, int]:
    """Assign whole evaluation batches to one worker, preserving the global row order."""
    size = QUALITY_BATCH_SIZE
    blocks = (1000 + size - 1) // size
    if not 0 <= index < count <= blocks:
        raise ValueError(
            "Use a zero-based slice index and a positive slice count up to the batch count"
        )
    return (blocks * index // count) * size, min(1000, (blocks * (index + 1) // count) * size)


def label(source: str, number: int | None, checkpoint: str, settings: dict, fused_rgb: bool) -> str:
    """Match the immutable result identifier of an optimized BF16 graph or its native reference."""
    if number is None:
        if checkpoint != "model" or settings or fused_rgb:
            raise ValueError("No graph options for stock references")
        return source + "_stock_917"
    if number < 0 or number > 9999 or not checkpoint.replace("_", "").isalnum():
        raise ValueError("Choose a run ID and a simple checkpoint label")
    variant = ["bfloat16"]
    variant.extend(
        f"{key}{settings[key]}"
        for key in ("noise", "calls", "shift", "correction")
        if key in settings
    )
    if fused_rgb:
        variant.extend(["context", "rgb"])
    return f"run_{number:04d}_{checkpoint}_" + "_".join(variant) + "_optimized_graph_917"


@torch.inference_mode()
def measure_part(
    source: str,
    number: int | None,
    checkpoint: str,
    settings: dict,
    fused_rgb: bool,
    begin: int,
    end: int,
    include_texture: bool,
) -> dict[str, Tensor]:
    """Measure [begin,end) into CPU arrays [N] for distances and [N,...] for texture diagnostics."""
    from confirm import AXIS, DIGEST, reference, texture

    truth = np.load(AXIS / "rgb.npy", mmap_mode="c")
    if hashlib.sha256(truth).hexdigest() != DIGEST:
        raise ValueError("Axis inputs changed")
    codes = torch.from_numpy(np.load(AXIS / (source + ".npy"), mmap_mode="c"))
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.manual_seed(917)
    if number is None:
        _, decode, _ = reference(source + "_stock")
    else:
        from runtime import load

        decode, details = load(
            number,
            checkpoint,
            "bfloat16",
            False,
            True,
            settings=settings,
            optimized=True,
            fused_context=fused_rgb,
            fused_rgb=fused_rgb,
        )
    network = build(torch.device("cuda"))
    torch.manual_seed(917)
    if begin and number is not None and "noise" in details:
        noise = torch.empty((1, 32, 128, 128), device="cuda", dtype=torch.float32)
        for _ in range(begin):
            noise.normal_()
    batches = []
    for targets, inputs in zip(
        torch.from_numpy(truth[begin:end]).split(QUALITY_BATCH_SIZE),
        codes[begin:end].split(QUALITY_BATCH_SIZE),
        strict=True,
    ):
        image = decode(inputs.cuda()).float().clamp(0, 1).mul(255).round().div(255)
        target = targets.cuda().permute(0, 3, 1, 2).float() / 255
        psnr = -10 * (image - target).double().square().mean((1, 2, 3)).clamp_min(1e-12).log10()
        record = measure(image, target, network)
        if include_texture:
            record.update(texture(image, target))
        batches.append({k: v.cpu() for k, v in dict(psnr=psnr, **record).items()})
    return {k: torch.cat([batch[k] for batch in batches]) for k in batches[0]}


def supplement(
    source: str,
    number: int | None = None,
    checkpoint: str = "model",
    settings: dict | None = None,
    fused_rgb: bool = False,
    part: tuple[int, int] | None = None,
    merge: int | None = None,
) -> None:
    """Supplement a full Axis replay or one slice, verifying every paired image before publication."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from confirm import AXIS, DESTINATION, texture_summary

    settings = settings or {}
    name = label(source, number, checkpoint, settings, fused_rgb)
    folder = DESTINATION / AXIS.name
    path = folder / "fidelity" / (name + ".safetensors")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    metadata = json.loads((folder / (name + ".json")).read_bytes())
    if (
        metadata["source"],
        metadata["dataset"],
        metadata["seed"],
        metadata["count"],
        metadata["hff"],
    ) != (source, AXIS.name, 917, 1000, None):
        raise ValueError(name)
    original = load_file(folder / (name + ".safetensors"))

    def partial(index: int, count: int) -> Path:
        return folder / "slices" / f"{name}_{index:03d}_of_{count:03d}.safetensors"

    if merge is not None:
        partition(0, merge)
        fragments = [load_file(partial(i, merge)) for i in range(merge)]
        for i, fragment in enumerate(fragments):
            first, last = partition(i, merge)
            if set(fragment) != set(fragments[0]) or any(
                len(v) != last - first for v in fragment.values()
            ):
                raise ValueError("Mismatched partial measurements")
        values = {key: torch.cat([item[key] for item in fragments]) for key in fragments[0]}
    else:
        begin, end = partition(*part) if part is not None else (0, 1000)
        values = measure_part(
            source,
            number,
            checkpoint,
            settings,
            fused_rgb,
            begin,
            end,
            "phase_error" not in original,
        )
        if part is not None:
            torch.testing.assert_close(
                values["psnr"], original["psnr"][begin:end], atol=1e-5, rtol=0
            )
            destination = partial(*part)
            destination.parent.mkdir(exist_ok=True)
            temporary = destination.with_suffix(".pending")
            save_file(values, temporary)
            temporary.replace(destination)
            print(name, begin, end, "PSNR verified", flush=True)
            return
    torch.testing.assert_close(values["psnr"], original["psnr"], atol=1e-5, rtol=0)
    if not all(len(v) == 1000 and v.isfinite().all() for v in values.values()) or not all(
        values[key].shape == (1000,) for key in ("psnr", *FIELDS)
    ):
        raise ValueError("Invalid per-image measurements")
    temporary = path.with_suffix(".pending")
    notes = {}
    if "phase_error" in values:
        notes["texture"] = json.dumps(texture_summary(values), allow_nan=False)
    save_file(values, temporary, metadata=notes)
    temporary.replace(path)
    print(
        name,
        "Max PSNR drift",
        (values["psnr"] - original["psnr"]).abs().max().item(),
        {k: values[k].double().mean().item() for k in FIELDS},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument(
        "--run", type=int, help="Training run with an optimized BF16 graph measurement"
    )
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--noise", type=float)
    parser.add_argument("--calls", type=int)
    parser.add_argument("--shift", type=float)
    parser.add_argument("--correction", type=float)
    parser.add_argument("--fused-rgb", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--part", type=int, nargs=2, metavar=("INDEX", "COUNT"))
    mode.add_argument("--merge", type=int)
    args = parser.parse_args()
    options = {
        k: v
        for k, v in vars(args).items()
        if k in ("noise", "calls", "shift", "correction") and v is not None
    }
    supplement(
        args.source,
        args.run,
        args.checkpoint,
        options,
        args.fused_rgb,
        tuple(args.part) if args.part else None,
        args.merge,
    )
