"""Check that the public detail and guidance settings remain useful after fine-tuning."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.hff.immerkaer import estimate_immerkaer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment import AXIS, COMMIT, OUTPUT, RELEASE, PublicPipe, filename, public, write

SETTINGS = ((-1.0, 1.0), (0.25, 1.0), (0.55, 1.0), (0.80, 1.0), (0.90, 1.0), (0.90, 1.6))


def measure(pixels: Tensor, reference: Tensor, default: Tensor) -> Tensor:
    """Unit RGB [1,3,1024,1024] to a row of detail level, fidelity, shift and clipping measures."""
    clipped = (pixels.le(0) | pixels.ge(1)).float().mean()
    rgb = pixels.float().clamp(0, 1).mul(255).round() / 255
    psnr = -10 * (rgb - reference).square().mean().clamp_min(1e-10).log10()
    difference = (rgb - default).square().mean().sqrt() * 255
    hff = estimate_immerkaer(rgb).squeeze()
    return torch.stack((hff, psnr, difference, clipped))


@torch.inference_mode()
def check(pipe: PublicPipe, count: int) -> dict:
    """Keep the exact same latent, translation draw and Gaussian starts across every setting."""
    indices = np.linspace(0, 999, num=count, dtype=np.int32).tolist()
    path = filename(AXIS, pipe.source, 1024 // pipe.factor)
    codes = np.load(path, mmap_mode="c")
    targets = np.load(AXIS / "rgb.npy", mmap_mode="c")
    rows = []
    for index in indices:
        source = public(pipe.source, torch.from_numpy(codes[index : index + 1]))
        target = (
            torch.tensor(targets[index : index + 1], device="cuda").permute(0, 3, 1, 2).float()
            / 255
        )
        settings = []
        for i, (hff, guidance) in enumerate(SETTINGS):
            rgb = pipe.decode(pipe.latents(source, index, hff, guidance))
            if rgb.shape != target.shape:
                raise ValueError((rgb.shape, target.shape))
            if not i:
                default = rgb.float().clamp(0, 1).mul(255).round() / 255
            settings.append(measure(rgb, target, default))
        rows.append(torch.stack(settings))
    matrix = torch.stack(rows).cpu().numpy()
    if not np.isfinite(matrix).all():
        raise ValueError(pipe.files)
    levels = matrix.mean(0).tolist()
    values = [
        dict(hff=h, guidance=g, estimated=y[0], psnr=y[1], drift=y[2], clipped=y[3])
        for (h, g), y in zip(SETTINGS, levels, strict=True)
    ]
    return dict(
        runtime=COMMIT,
        files=pipe.files,
        indices=indices,
        settings=values,
        monotonic_fraction=float((np.diff(matrix[:, 1:5, 0], axis=1) > 0).all(1).mean()),
        mean_response=float((matrix[:, 4, 0] - matrix[:, 1, 0]).mean()),
        guidance_response=float((matrix[:, 5, 0] - matrix[:, 4, 0]).mean()),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        nargs="+",
        required=True,
        help="source:size:factor:control|candidate|upscaler[:calls]",
    )
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        raise ValueError(args.count)
    root = OUTPUT / "controls" / args.label / str(args.count)
    root.mkdir(exist_ok=True, parents=True)
    for spec in args.cases:
        source, size, factor, kind, *calls = spec.split(":")
        if kind not in ("control", "candidate", "upscaler") or int(factor) not in (2, 4):
            raise ValueError(spec)
        pipe = PublicPipe(
            source, int(size), int(calls[0]) if calls else 1, int(factor), kind, args.release
        )
        path = root / (spec.replace(":", "_") + ".json")
        if path.exists():
            result = json.loads(path.read_text())
            if result["files"] != pipe.files:
                raise FileExistsError(path)
        else:
            result = dict(case=spec, **check(pipe, args.count))
            write(path, result)
        print(
            spec,
            result["mean_response"],
            result["guidance_response"],
            result["monotonic_fraction"],
            flush=True,
        )
        del pipe
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
