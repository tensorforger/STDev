"""Distributed Axis v1 1k roundtrips in exactly the AR9 batch order within each batch."""

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed
from torch import nn

from stdev.benchmark.fid import FIDEvaluator, FIDReference
from stdev.benchmark.image_quality import FID_PATCH_SIZE
from stdev.benchmark.metrics import ciede2000, rgb_to_lab
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, BENCHMARK_DATA_DIRECTORY
from stdev.pipelines.vae.engine import aggregate, rank, world

AXIS = "axis_v1_1k_flux2_2x"
CACHE = BENCHMARK_CACHE_DIRECTORY / AXIS
DATA = BENCHMARK_DATA_DIRECTORY / AXIS


def evaluator() -> FIDEvaluator:
    references = []
    for name, size in (("fid", None), ("patch_fid", FID_PATCH_SIZE)):
        stats = CACHE / f"{name}_stats_1000.pt"
        if not stats.is_file():
            raise FileNotFoundError(stats)
        references.append(
            FIDReference(name, str(DATA / "ground_truth"), str(stats), patch_size=size)
        )
    result = FIDEvaluator(references, image_size=1024, batch_size=16)
    if rank() != 0:
        for reference in result.real_statistics.values():
            for value in reference.values():
                value.zero_()
    return result


@torch.no_grad()
def inference_copy(
    model: nn.Module, ema: nn.Module | None = None, use_ema: bool = False
) -> nn.Module:
    """Copy the authoritative state into a separate bf16 model on each worker."""
    local = ema if use_ema and rank() == 0 else model
    network = copy.deepcopy(local).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    if use_ema and world() > 1:
        for value in network.state_dict().values():
            distributed.broadcast(value, 0)
    return network.eval().requires_grad_(False)


@torch.no_grad()
def axis(
    model: nn.Module, directory: Path, label: str, step: int, *, record_patches: bool = False
) -> dict[str, float]:
    """Full 1,000-photo roundtrip with one real reference contribution across DDP ranks."""
    started = time.monotonic()
    names = json.loads((DATA / "manifest.json").read_text())["sample_names"]
    assert names == [f"{i:04d}" for i in range(1000)]
    source = np.load(CACHE / "rgb.npy", mmap_mode="r")
    assert source.shape == (1000, 1024, 1024, 3) and source.dtype == np.uint8
    metric = evaluator()
    if record_patches:
        features = torch.zeros(1000, 16, 2048, device="cuda")
        observed = []

        def capture(layer: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            """Record each [N,2048] FP32 batch before the FID moment reduction."""
            observed.append(output.detach().view(-1, 2048))

        handle = metric.metrics[FID_PATCH_SIZE].inception.register_forward_hook(capture)
    fields = ("mse", "psnr", "ciede2000")
    samples = torch.zeros((len(names), len(fields)), dtype=torch.float64, device="cuda")
    for start in range(4 * rank(), len(names), 4 * world()):
        original = (
            torch.from_numpy(source[start : start + 4].copy()).cuda().permute(0, 3, 1, 2).float()
            / 255
        )
        reconstruction = (
            model.decode(model.encode(original).float()).clamp(0, 1).mul(255).round().div(255)
        )
        assert reconstruction.shape == original.shape
        metric.update(reconstruction)
        if record_patches:
            features[start : start + 4] = torch.cat(observed).reshape(4, 16, 2048)
            observed.clear()
        mse = (
            (reconstruction.double() - original.double()).square().mean((1, 2, 3)).clamp_min(1e-12)
        )
        difference = ciede2000(rgb_to_lab(reconstruction.double()), rgb_to_lab(original.double()))
        samples[start : start + 4] = torch.stack(
            [mse, 10 * torch.log10(1.0 / mse), difference.mean((1, 2))], 1
        )
    samples = aggregate(samples)
    if record_patches:
        handle.remove()
        features = aggregate(features)
        if not features.isfinite().all() or not (features.abs().sum(-1) > 0).all():
            raise ValueError("Incomplete patch feature capture")
    if not (samples[:, 0] > 0).all():
        raise ValueError("Incomplete Axis evaluation")
    counts = aggregate(
        torch.stack([value.fake_features_num_samples for value in metric.metrics.values()])
    )
    if counts.tolist() != [1000, 16000]:
        raise ValueError(counts.tolist())
    result = metric.compute()
    result.update(dict(zip(fields, samples.mean(0).tolist(), strict=True)))
    if not all(map(math.isfinite, result.values())):
        raise FloatingPointError(result)
    if rank() == 0:
        directory.mkdir(parents=True, exist_ok=True)
        record = dict(
            settings=dict(
                benchmark=AXIS,
                weights=label,
                step=step,
                dtype="bfloat16",
                num_samples=len(names),
                sampler="posterior mean",
                hff=None,
            ),
            quality=result,
            seconds=time.monotonic() - started,
        )
        (directory / "metrics.json").write_text(json.dumps(record, indent=2))
        (directory / "per_image.json").write_text(
            json.dumps(
                dict(sample_names=names, **dict(zip(fields, samples.T.tolist(), strict=True)))
            )
        )
        if record_patches:
            np.save(directory / "patch_features.npy", features.cpu().numpy())
        print("Axis", record, flush=True)
    return result
