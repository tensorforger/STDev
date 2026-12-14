"""Measure the local FLUX.2 initialization alone before any optimization step."""

import argparse
import json
import sys

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
import vae_roundtrip as standard


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("window", type=int, choices=[4, 8, 16, 32])
    args = parser.parse_args()
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0044.py")
    module = sys.modules[type(run).__module__]
    model = module.LocalFlux(pretrained=True).eval()
    for part in model.modules():
        if isinstance(part, module.WindowAttention):
            part.window = args.window
    model.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    directory = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / f"initial_window_{args.window}"
    directory.mkdir(exist_ok=True, parents=True)
    names = json.loads((standard.DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"]
    assert len(names) == 1000

    class Packed(standard.GroundTruthSet):
        data = np.load(standard.STATISTICS_DIRECTORY / "rgb.npy", mmap_mode="r")

        def load_pixels(self, names: list[str]) -> torch.Tensor:
            """CUDA RGB float32 [B,3,1024,1024] in [0,1] from the lossless mirror."""
            pixels = self.data[[int(name) for name in names]]
            return torch.from_numpy(pixels).cuda().permute(0, 3, 1, 2).float() / 255

    ground_truth = Packed(standard.DATASET_DIRECTORY / "ground_truth", names)
    quality, per_image = standard.evaluate_roundtrip(
        model, ground_truth, standard.STATISTICS_DIRECTORY, directory / "images"
    )
    record = dict(
        window=args.window,
        updates=0,
        sampler="posterior mean",
        hff=None,
        num_samples=len(names),
        quality=quality,
        speed=standard.measure_speed(model),
    )
    (directory / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    (directory / "per_image.json").write_text(json.dumps(dict(sample_names=names, **per_image)))
    print("Initial", args.window, quality)


if __name__ == "__main__":
    main()
