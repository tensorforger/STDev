"""Localize a visual failure by decoding every intermediate of a measured public chain."""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional

from stdev.benchmark.image_quality import save_image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment import (
    AXIS,
    COMMIT,
    HOLDOUT,
    OUTPUT,
    RELEASE,
    PublicPipe,
    TranslateSettings,
    UpscaleSettings,
    filename,
    public,
    write,
)
from inputs import Native
from public_panel import Case


def record(
    directory: Path, stage: str, image: Tensor, reference: Tensor, box: list[int] | None
) -> dict:
    """Unit RGB [1,3,H,W] output and byte RGB [1,3,1024,1024] reference. Return matched dB."""
    extent = image.shape[-1]
    if image.shape != (1, 3, extent, extent) or 1024 % extent or not image.isfinite().all():
        raise ValueError((stage, image.shape))
    target = functional.avg_pool2d(reference.float(), 1024 // extent)
    difference = (image.clamp(0, 1).float().mul(255).round() - target).double() / 255
    mse = difference.square()
    result = dict(side=extent, db=float(-10 * mse.mean().clamp_min(1e-12).log10()))
    if box is not None:
        left, top, right, bottom = [x * extent // 1024 for x in box]
        if not 0 <= left < right <= extent or not 0 <= top < bottom <= extent:
            raise ValueError(box)
        area = mse[:, :, top:bottom, left:right]
        result["local_db"] = float(-10 * area.mean().clamp_min(1e-12).log10())
    save_image(image[0], directory / (stage + ".png"))
    return result


@torch.inference_mode()
def trace(path: Path, args: argparse.Namespace) -> None:
    report = json.loads(path.read_text())
    case = Case.parse(report["spec"])
    if report["runtime"] != COMMIT or case.source == "ay" or case.kind == "native":
        raise ValueError(path)
    data = {AXIS.name: AXIS, HOLDOUT.name: HOLDOUT}[report["dataset"]]
    observations = np.load(
        filename(data, case.source, 1024 // case.factor, case.variant), mmap_mode="c"
    )
    targets = np.load(data / "rgb.npy", mmap_mode="c")
    with safe_open(path.with_suffix(".safetensors"), framework="np") as handle:
        expected = handle.get_tensor("psnr")
    case_root = OUTPUT / "chain" / path.parents[1].name / data.name / path.stem
    if not all(0 <= i < len(observations) for i in args.indices):
        raise ValueError(args.indices)

    def reference(i: int) -> Tensor:
        """Aligned CUDA byte RGB [1,3,1024,1024] reference."""
        return torch.from_numpy(targets[i : i + 1]).permute(0, 3, 1, 2).cuda()

    results = {}
    codec = Native(case.source)
    for i in args.indices:
        directory = case_root / f"{i:04d}"
        target = reference(i)
        native = codec.decode(torch.from_numpy(observations[i : i + 1]).float().cuda())[:, :3]
        results[i] = {
            "original": record(directory, "original", target / 255, target, args.box),
            "native": record(directory, "native", native, target, args.box),
        }
    del codec
    gc.collect()
    torch.cuda.empty_cache()
    pipe = PublicPipe(
        case.source, case.size, case.calls, case.factor, case.kind, args.release, case.effort
    )
    if pipe.files != report["files"]:
        raise ValueError("The loaded files differ from the measured ones")
    for i in args.indices:
        directory = case_root / f"{i:04d}"
        target = reference(i)
        source = public(case.source, torch.from_numpy(observations[i : i + 1]))
        state = pipe.translator.translate(source, TranslateSettings(seed=917))
        stage = "translated"
        results[i][stage] = record(directory, stage, pipe.decode(state), target, args.box)
        for depth in range(case.factor.bit_length() - 1):
            state = pipe.upscaler.upscale(
                state, UpscaleSettings(seed=i + 100000 * depth, hff=-1.0, guidance=1.0)
            )
            stage = f"pass{depth + 1}"
            results[i][stage] = record(directory, stage, pipe.decode(state), target, args.box)
        if abs(expected[i] - results[i][stage]["db"]) > 0.001:
            raise ValueError((path, i, expected[i], results[i][stage]))
        write(
            directory / "trace.json",
            dict(
                spec=report["spec"],
                dataset=data.name,
                files=pipe.files,
                index=i,
                box=args.box,
                stages=results[i],
            ),
        )
        print(
            path.stem,
            i,
            {name: round(r.get("local_db", r["db"]), 2) for name, r in results[i].items()},
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument(
        "--box", type=int, nargs=4, help="Optional left, top, right, bottom in output pixels"
    )
    parser.add_argument("--release", type=Path, default=RELEASE)
    args = parser.parse_args()
    for path in args.records:
        trace(path, args)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
