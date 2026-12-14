"""Cross-check distributed roundtrip evaluation against the retained AR9 teacher."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed

from stdev.benchmark.fid import split_into_patches
from stdev.benchmark.image_quality import FID_PATCH_SIZE
from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, research_run_directory
from stdev.pipelines.vae.engine import aggregate, initialize, rank, world
from stdev.pipelines.vae.evaluation import CACHE, axis, evaluator, inference_copy
from stdev.pipelines.vae.model import LocalKVAE, verify_file


@torch.no_grad()
def record_originals(directory: Path) -> None:
    """Retain the original 16 patch features per Axis image in the AR9 batch order."""
    images = np.load(CACHE / "rgb.npy", mmap_mode="r")
    network = evaluator().metrics[FID_PATCH_SIZE].inception.eval()
    features = torch.zeros(1000, 16, 2048, device="cuda")
    for start in range(16 * rank(), 1000, 16 * world()):
        batch = torch.from_numpy(images[start : start + 16].copy()).cuda()
        patches = split_into_patches(batch.permute(0, 3, 1, 2).contiguous(), FID_PATCH_SIZE)
        features[start : start + len(batch)] = network(patches).reshape(len(batch), 16, 2048)
    features = aggregate(features)
    if not features.isfinite().all() or not (features.abs().sum(-1) > 0).all():
        raise ValueError("Missing or invalid original patch features")
    if rank() == 0:
        np.save(directory / "original_features.npy", features.cpu().numpy())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-patches", action="store_true")
    args = parser.parse_args()
    initialize()
    source = research_run_directory("ar09_vae", "run_0133")
    directory = BENCHMARK_OUTPUTS_DIRECTORY / "vae_roundtrip_axis_v1_1k" / "production_v1_0133"
    path = source / "checkpoints" / "model.pt"
    verify_file(path, "385f2e47bee090ec9f808ac88976d12107d02836f911b454bcb8997b55d856b3")
    network = LocalKVAE()
    network.load_state_dict(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
    result = axis(
        inference_copy(network), directory, "AR9 0133", 46960, record_patches=args.record_patches
    )
    original = json.loads((source / "benchmark" / "metrics.json").read_text())["quality"]
    for field in original:
        if abs(original[field] - result[field]) > 1e-5:
            raise ValueError(f"{field} benchmark changed from {original[field]} to {result[field]}")
    if args.record_patches:
        record_originals(directory)
    if world() > 1:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
