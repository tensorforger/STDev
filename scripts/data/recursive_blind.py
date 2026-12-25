"""Hold out small structured errors and lossy RGB compression from the training simulations."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from inputs import ALL, AXIS, HOLDOUT, Native, filename


def jpeg(image: np.ndarray) -> np.ndarray:
    """Simulate an intermediate lossy file on one HWC RGB byte image."""
    success, encoded = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 72])
    if not success:
        raise OSError("JPEG compression failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def perturb(native: Tensor, generator: torch.Generator) -> Tensor:
    """Add correlated noise to normalized native [B,C,h,w] means in the held-out stress test."""
    options = dict(device=native.device, generator=generator)
    small = torch.randn(*native.shape[:2], 8, 8, **options)
    smooth = functional.interpolate(small, native.shape[-2:], mode="bicubic", align_corners=False)
    return native + 0.025 * torch.randn(native.shape, **options) + 0.0125 * smooth


@torch.no_grad()
def simulate(name: str, codec: Native, dataset: Path, mode: str, side: int = 512) -> None:
    """Starting from a held-out posterior mean, decode once and re-encode the damaged image."""
    if dataset not in (AXIS, HOLDOUT) or side not in (256, 512):
        raise ValueError(dataset)
    source = filename(dataset, name, side)
    path = filename(dataset, name, side, "_" + mode)
    if path.exists():
        return
    data = np.load(source, mmap_mode="r")
    if len(data) != 1000:
        raise ValueError(data.shape)
    target = np.lib.format.open_memmap(path.with_suffix(".pending"), "w+", np.float16, data.shape)
    seed = (166363 if dataset == AXIS else 205691) + (512 - side)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    deviations = []
    errors = []
    rgb = np.load(filename(dataset, "rgb", side), mmap_mode="r")
    with ThreadPoolExecutor(4) as pool:
        for index in range(0, len(data), 4):
            codes = torch.tensor(data[index : index + 4], device="cuda").float()
            noisy = perturb(codes, generator) if mode == "mild" else codes
            decoded = codec.decode(noisy).clamp(0, 1)
            if mode == "jpeg":
                raw = (decoded[:, :3] * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                pixels = np.stack(list(pool.map(jpeg, raw)))
                decoded = torch.tensor(pixels, device="cuda").permute(0, 3, 1, 2).float() / 255
            actual = (
                torch.tensor(rgb[index : index + 4], device="cuda").permute(0, 3, 1, 2).float()
                / 255
            )
            errors.extend(
                (
                    -10
                    * (decoded[:, :3] - actual).square().mean((1, 2, 3)).clamp_min(1e-10).log10()
                ).tolist()
            )
            encoded = codec.encode(decoded)
            deviations.extend((encoded - codes).square().mean((1, 2, 3)).sqrt().tolist())
            target[index : index + 4] = encoded.half().cpu().numpy()
    if not np.isfinite(target).all():
        raise ValueError(path)
    target.flush()
    report = dict(
        mode=mode,
        count=len(data),
        seed=seed,
        change_rms=float(np.mean(deviations)),
        input_psnr=float(np.mean(errors)),
        source_sha256=hashlib.sha256(data).hexdigest(),
        sha256=hashlib.sha256(target).hexdigest(),
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    path.with_suffix(".pending").replace(path)
    print(path, report, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True, choices=ALL[:-1])
    parser.add_argument("--modes", nargs="+", choices=("mild", "jpeg"), default=("mild", "jpeg"))
    parser.add_argument("--sides", type=int, nargs="+", choices=(256, 512), default=(512,))
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for source in args.sources:
        codec = Native(source)
        for mode in args.modes:
            for side in args.sides:
                simulate(source, codec, HOLDOUT if args.holdout else AXIS, mode, side)
        del codec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
