"""AR09 adaptation of the canonical Axis 1k roundtrip benchmark."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import REPOSITORY_ROOT


class SingleForward(nn.Module):
    """Time one decoder call, including for iterative pixel decoders."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """RGB [B,3,H,W] in [0,1] to [B,32,1,H/8,W/8] on CUDA."""
        return self.model.encode(pixels)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """CUDA [B,32,1,h,w] to [B,3,8h,8w] in one call."""
        return self.model.single_forward(latents)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
    import vae_roundtrip as standard

    torch.manual_seed(0)
    experiment = load_run(arguments.run)
    model = experiment.load(arguments.smoke)
    torch.manual_seed(0)
    directory = experiment.directory(arguments.smoke) / "benchmark"
    names = json.loads((standard.DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"]
    assert len(names) == 1000
    if arguments.smoke:
        names = names[: standard.SMOKE_NUM_SAMPLES]

    class PackedGroundTruth(standard.GroundTruthSet):
        pixels = np.load(standard.STATISTICS_DIRECTORY / "rgb.npy", mmap_mode="r")

        def load_pixels(self, names: list[str]) -> torch.Tensor:
            """Return CUDA float32 RGB [B,3,1024,1024] in [0,1] from the lossless mirror."""
            images = self.pixels[[int(name) for name in names]]
            return torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255.0

    ground_truth = PackedGroundTruth(standard.DATASET_DIRECTORY / "ground_truth", names)
    assert model.encode(ground_truth.load_pixels(names[:1])).shape == (1, 32, 1, 128, 128)
    with tempfile.TemporaryDirectory() as temporary:
        quality, per_image = standard.evaluate_roundtrip(
            model,
            ground_truth,
            Path(temporary) if arguments.smoke else standard.STATISTICS_DIRECTORY,
            None if arguments.smoke else directory / "images",
        )
    assert all(map(math.isfinite, quality.values()))
    metrics = {
        "settings": {
            "vae": experiment.get_name(),
            "weights": "model.pt",
            "dtype": "torch.bfloat16",
            "num_samples": len(names),
            "sampler": getattr(model, "sampler", "posterior mean"),
            "hff": None,
        },
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "quality": quality,
        "speed": standard.measure_speed(SingleForward(model)),
    }
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (directory / "per_image.json").write_text(json.dumps({"sample_names": names, **per_image}))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
