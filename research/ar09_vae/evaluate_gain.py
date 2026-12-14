"""Evaluate local output sharpening on a frozen AR09 checkpoint with the same Axis protocol."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import REPOSITORY_ROOT


class Sharpen(nn.Module):
    def __init__(self, model: nn.Module, amount: float) -> None:
        super().__init__()
        self.model = model
        self.amount = amount

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """RGB [B,3,H,W] in [0,1] to posterior means [B,32,1,H/8,W/8]."""
        return self.model.encode(pixels)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Means [B,32,1,h,w] to unclamped RGB [B,3,8h,8w] on the [0,1] scale."""
        result = self.model.decode(latents)
        high = result - functional.avg_pool2d(result, 3, 1, 1, count_include_pad=False)
        return result + self.amount * (
            high - functional.avg_pool2d(high, 3, 1, 1, count_include_pad=False)
        )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--gain", type=float, default=0.18)
    args = parser.parse_args()
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
    import vae_roundtrip as standard

    run = load_run(args.run)
    model = Sharpen(run.load(False), args.gain)
    assert not hasattr(model.model, "sampler")
    directory = run.directory() / "samplers" / f"gain_{args.gain}"
    names = json.loads((standard.DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"]
    assert len(names) == 1000
    data = standard.GroundTruthSet(standard.DATASET_DIRECTORY / "ground_truth", names)
    quality, per_image = standard.evaluate_roundtrip(
        model, data, standard.STATISTICS_DIRECTORY, directory / "images"
    )
    metrics = dict(
        run=run.get_name(), gain=args.gain, quality=quality, speed=standard.measure_speed(model)
    )
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (directory / "per_image.json").write_text(json.dumps({"sample_names": names, **per_image}))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
