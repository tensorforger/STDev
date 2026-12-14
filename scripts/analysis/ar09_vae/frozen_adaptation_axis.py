"""Evaluate short encoder continuations without replacing the original frozen checkpoints."""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "research" / "ar09_vae" / "learnability"))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(Path(__file__).parent))
import vae_roundtrip as standard
from common import get_vae, write_json
from frozen_adaptation import OUTPUT, UPDATES
from frozen_curve import read, verify
from patch_effect import digest


class PairedGroundTruth(standard.GroundTruthSet):
    pixels = np.load(standard.STATISTICS_DIRECTORY / "rgb.npy", mmap_mode="r")

    def load_pixels(self, names: list[str]) -> torch.Tensor:
        """Return CUDA float32 RGB [B,3,1024,1024] in [0,1] from the lossless Axis mirror."""
        data = self.pixels[[int(name) for name in names]]
        return torch.from_numpy(data).cuda().permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def benchmark(name: str, arm: str) -> None:
    started = time.monotonic()
    folder = OUTPUT / name / arm
    path = folder / "probe.pt"
    meta = read(folder / "metrics.json")
    assert (
        meta["initial"] == verify(name)
        and meta["steps"] == UPDATES
        and meta["tune"] == (arm == "joint")
    )
    model = get_vae(name).eval().requires_grad_(False)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    names = read(standard.DATASET_DIRECTORY / "manifest.json")["sample_names"]
    assert names == [f"{i:04d}" for i in range(1000)]
    source = PairedGroundTruth(standard.DATASET_DIRECTORY / "ground_truth", names)
    target = folder / "axis"
    torch.manual_seed(0)
    quality, per_image = standard.evaluate_roundtrip(
        model, source, standard.STATISTICS_DIRECTORY, target / "images"
    )
    assert all(map(math.isfinite, quality.values())) and len(per_image["psnr"]) == 1000
    write_json(target / "per_image.json", dict(sample_names=names, **per_image))
    settings = dict(
        vae=name,
        arm=arm,
        source=meta["initial"],
        updates=UPDATES,
        dtype="torch.bfloat16",
        sampler="posterior mean",
        hff=None,
        num_samples=1000,
        weights=digest(path),
    )
    write_json(target / "metrics.json", dict(settings=settings, quality=quality))
    print(name, arm, quality, time.monotonic() - started, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("0140", "0141"))
    parser.add_argument("arm", choices=("decoder", "joint"))
    args = parser.parse_args()
    benchmark(args.name, args.arm)


if __name__ == "__main__":
    main()
