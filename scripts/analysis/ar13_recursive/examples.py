"""Replay individual benchmark frames without changing scores, checking each against its stored PSNR."""

import argparse
import gc
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor

from stdev.benchmark.image_quality import save_image
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import AXIS, HOLDOUT, SAMPLES, FrozenAy, Renderer, Route, filename


def public_frames(
    result: dict, root: Path, indices: list[int], release: Path | None
) -> Iterator[tuple[int, Tensor]]:
    """Yield public predictions [3,1024,1024] on CUDA in unit RGB after the pinned CPU sampler."""
    from deployment import COMMIT, RELEASE, PublicPipe, public

    source, size, scale, kind, *extra = result["spec"].split(":")
    calls, variant, effort = extra + ["1", "", "high"][len(extra) :]
    pipe = PublicPipe(source, int(size), int(calls), int(scale), kind, release or RELEASE, effort)
    if result["files"] != pipe.files or result["runtime"] != COMMIT:
        raise ValueError("Public model or library has changed")
    codes = np.load(filename(root, source, 1024 // int(scale), variant), mmap_mode="c")
    for index in indices:
        x = public(source, torch.from_numpy(codes[index : index + 1]))
        yield index, pipe.decode(pipe.latents(x, index))[0]


def research_frames(
    result: dict, root: Path, indices: list[int], teacher: FrozenAy
) -> Iterator[tuple[int, Tensor]]:
    """Use identical batch-eight noise and model grouping for unit CUDA RGB [3,1024,1024] frames."""
    route = Route(**result["route"])
    renderer = Renderer(route, teacher)
    codes = route.inputs(root, result["count"])
    targets = sorted({index // 8 * 8 for index in indices})
    for start in range(0, targets[-1] + 1, 8):
        if start in targets:
            renderer.index = start
            pixels = renderer(codes[start : start + 8].cuda())
            for i in indices:
                if start <= i < start + 8:
                    yield i, pixels[i - start]
        elif route.factor == 1:
            torch.randn(
                8,
                48 if renderer.translation.rgba else 32,
                128,
                128,
                generator=renderer.random,
                device="cuda",
            )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--indices", nargs="+", type=int, default=SAMPLES)
    parser.add_argument("--release", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    teacher = None
    for path in args.records:
        result = json.loads(path.read_text())
        root = {AXIS.name: AXIS, HOLDOUT.name: HOLDOUT}[result["dataset"]]
        target = np.load(root / "rgb.npy", mmap_mode="c")
        indices = sorted(i for i in set(args.indices) if 0 <= i < result["count"])
        if not indices:
            raise ValueError("No examples requested on this split")
        folder = path.with_suffix("")
        with safe_open(path.with_suffix(".safetensors"), framework="numpy") as handle:
            expected = handle.get_tensor("psnr")
        missing = [i for i in indices if not (folder / f"{i:04d}.png").is_file()]
        if missing:
            if "spec" in result:
                teacher = None
                frames = public_frames(result, root, missing, args.release)
            else:
                if teacher is None:
                    teacher = FrozenAy()
                frames = research_frames(result, root, missing, teacher)
            for index, rgb in frames:
                if rgb.shape != (3, 1024, 1024) or not rgb.isfinite().all():
                    raise ValueError((path, index, rgb.shape))
                save_image(rgb, folder / f"{index:04d}.png")
            del frames
        deviations = []
        for i in indices:
            actual = cv2.imread(str(folder / f"{i:04d}.png"), cv2.IMREAD_COLOR)[:, :, ::-1]
            error = (actual.astype(np.float64) - target[i]) / 255
            observed = -10 * np.log10(max(1e-12, np.mean(error**2)))
            deviations.append(abs(observed - expected[i]))
        if max(deviations) > 0.02:
            raise ValueError((path, "PSNR mismatch", list(zip(indices, deviations, strict=True))))
        print(path.stem, len(indices), "max PSNR difference", round(max(deviations), 6), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
