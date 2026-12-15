"""Recompute ordered per-image Inception features for paired sensitivity diagnostics."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from torchmetrics.image.fid import FrechetInceptionDistance

from stdev.benchmark.fid import split_into_patches
from stdev.benchmark.image_quality import FID_BATCH_SIZE, FID_PATCH_SIZE, QUALITY_BATCH_SIZE
from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    RESEARCH_DIRECTORY,
)

PHASE = RESEARCH_DIRECTORY / "ar11_ayvae"
sys.path.insert(0, str(PHASE))
sys.path.insert(0, str(Path(__file__).parent))

from axis_examples import DESTINATION, EXAMPLES, Trajectory, rgb_baseline
from benchmark import AXIS, codec, read_codes
from paired_fid import FEATURES

COUNT = 1000


def real_pixels(device: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """Get ordered uint8 RGB targets [B,3,1024,1024] for a vector of CPU indices."""
    rgb = torch.from_numpy(np.load(AXIS / "rgb.npy", mmap_mode="c"))

    def read(indices: torch.Tensor) -> torch.Tensor:
        """[B] CPU indices to RGB bytes [B,3,1024,1024]."""
        return rgb[indices].to(device).permute(0, 3, 1, 2)

    return read


def predictor(
    name: str, effort: int | None, label: str | None
) -> tuple[Callable[[torch.Tensor], torch.Tensor], str, dict]:
    """Recreate a model or a native decoder from recorded benchmark settings."""
    if name == "bilinear":
        if effort is not None or label is not None:
            raise ValueError("The direct RGB baseline has no effort or sampler")
        report = json.loads((DESTINATION / "bilinear_1k.json").read_text())
        if report["dataset"] != AXIS.name or report["images"] != COUNT or report["align_corners"]:
            raise ValueError("Unexpected RGB reference configuration")

        def resize(indices: torch.Tensor) -> torch.Tensor:
            """[B] CPU indices to bilinearly enlarged RGB bytes [B,3,1024,1024] on CUDA."""
            return torch.stack(
                [(rgb_baseline(i) * 255).round().byte() for i in indices.tolist()]
            ).cuda()

        return (
            resize,
            name,
            dict(
                settings=report,
                effort=None,
                reference_patch_fid=report["patch_fid"],
                reference_psnr=report["psnr"],
                saved_examples="bilinear",
            ),
        )
    reference = name in ("flux", "qwen", "oracle")
    if reference:
        folder = BENCHMARK_OUTPUTS_DIRECTORY / AXIS.name / f"reference_{name}"
    elif len(name) == 4 and name.isdecimal():
        run = load_run(PHASE / "runs" / f"run_{name}.py")
        folder = run.directory() / "benchmark"
        if label and label.startswith("short4"):
            folder = (
                ANALYSIS_OUTPUTS_DIRECTORY
                / PHASE.name
                / "solver_probe"
                / name
                / "full"
                / "benchmark"
            )
    else:
        raise ValueError(f"Unknown run or reference {name}")
    if label:
        if Path(label).name != label:
            raise ValueError(label)
        folder /= label
    record = json.loads((folder / "metrics.json").read_text())
    settings, rows = record["settings"], record["rows"]
    if settings["dataset"] != AXIS.name or settings["images"] != COUNT or settings["hff"]:
        raise ValueError(settings)
    if effort is None and len(rows) == 1:
        effort = rows[0]["effort"]
    (row,) = [item for item in rows if item["effort"] == effort]
    if reference:
        source_name = name if name != "oracle" else "ay"
        decoder = codec(source_name)
    else:
        if run.source != settings["source"] or settings["run"] != run.get_name():
            raise ValueError(settings)
        decoder = codec("ay")
        source_name = run.source
        sampler = run.sampler(effort, settings, False)
        if "correction" in settings:
            sampler = Trajectory(sampler, settings["correction"])
    source = read_codes(source_name, COUNT)

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """[B] CPU indices to generated RGB bytes [B,3,1024,1024] on CUDA."""
        codes = source[indices].cuda()
        if not reference:
            codes = sampler(codes, settings["steps"])
        pixels = torch.cat(
            [
                decoder.decode(part.unsqueeze(2))[:, :3]
                for part in codes.split(1 if name == "qwen" else 4)
            ]
        )
        return pixels.clamp(0, 1).mul(255).round().byte()

    tag = "_".join(part for part in (name, label, f"e{effort}" if len(rows) > 1 else None) if part)
    return (
        predict,
        tag,
        dict(
            settings=settings,
            effort=effort,
            reference_patch_fid=row["patch_fid"],
            reference_psnr=row["psnr"],
            saved_examples=str(folder / f"images_{effort}"),
        ),
    )


def check_examples(
    tag: str, original: str, indices: torch.Tensor, predictions: torch.Tensor
) -> None:
    """Verify stored images and copy selected RGB predictions without loss.

    Args:
        indices: [B] CPU positions in the ordered Axis dataset.
        predictions: [B,3,1024,1024] uint8 RGB bytes on the inference device.
    """
    selected = {row[0] for row in EXAMPLES}
    for index, prediction in zip(indices.tolist(), predictions, strict=True):
        if index >= QUALITY_BATCH_SIZE and index not in selected:
            continue
        filename = f"{index:04d}.png"
        value = cv2.cvtColor(prediction.permute(1, 2, 0).cpu().numpy(), cv2.COLOR_RGB2BGR)
        if tag == "bilinear":
            expected = DESTINATION / "bilinear" / filename
        else:
            expected = Path(original) / filename
            if index < QUALITY_BATCH_SIZE and not expected.is_file():
                raise FileNotFoundError(expected)
        if expected.is_file():
            np.testing.assert_array_equal(value, cv2.imread(str(expected)))
        if index in selected and tag == "0000_short4":
            np.testing.assert_array_equal(value, cv2.imread(str(DESTINATION / "model" / filename)))
        if index in selected and tag not in ("0000_short4", "bilinear"):
            directory = DESTINATION / "variants" / tag
            directory.mkdir(exist_ok=True, parents=True)
            if not cv2.imwrite(str(directory / filename), value):
                raise OSError(directory / filename)


def compare_moments(features: torch.Tensor) -> dict:
    """Compare [1000,16,2048] FP32 CPU features to the benchmark's shared real statistics."""
    path = BENCHMARK_CACHE_DIRECTORY / AXIS.name / f"patch_fid_stats_{COUNT}.pt"
    moments = torch.load(path, weights_only=True, map_location="cpu")
    values = features.flatten(0, 1).double()
    assert len(values) == moments["real_features_num_samples"].item()
    mean_error = (values.sum(0) - moments["real_features_sum"]).abs().max() / len(values)
    second_error = (values.T @ values - moments["real_features_cov_sum"]).abs().max() / len(values)
    if max(mean_error, second_error) > 1e-4:
        raise ValueError(f"Mismatch in target statistics {mean_error}, {second_error}")
    return dict(mean_max_error=mean_error.item(), second_moment_max_error=second_error.item())


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--effort", type=int)
    parser.add_argument("--label")
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = time.monotonic()
    device = "cuda"
    target = real_pixels(device)
    real = args.name == "real"
    if real:
        predict, tag, metadata = target, args.name, {}
    else:
        predict, tag, metadata = predictor(args.name, args.effort, args.label)
    inception = (
        FrechetInceptionDistance(feature=2048, reset_real_features=False).to(device).inception
    )
    batch = FID_BATCH_SIZE if real else QUALITY_BATCH_SIZE
    features = []
    psnr = []
    for offset in range(0, COUNT, batch):
        indices = torch.arange(offset, min(offset + batch, COUNT))
        pixels = predict(indices)
        if args.examples and not real:
            check_examples(tag, metadata["saved_examples"], indices, pixels)
        patches = split_into_patches(pixels, FID_PATCH_SIZE)
        features.append(inception(patches).reshape(len(indices), 16, 2048).cpu())
        if not real:
            residual = (pixels.float() / 255).double() - (target(indices).float() / 255).double()
            mse = residual.square().mean((1, 2, 3)).clamp_min(1e-12)
            psnr.append(-10 * torch.log10(mse).cpu())
    tensors = dict(features=torch.cat(features))
    if real:
        metadata.update(compare_moments(tensors["features"]))
    else:
        tensors["psnr"] = torch.cat(psnr)
    FEATURES.mkdir(exist_ok=True, parents=True)
    file = FEATURES / f"{tag}.safetensors"
    save_file(tensors, file)
    metadata.pop("saved_examples", None)
    metadata.update(
        device=device,
        seconds=time.monotonic() - start,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    )
    file.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(tag, json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
