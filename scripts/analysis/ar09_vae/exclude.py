"""Recompute the standard metrics on a separately cached Axis sensitivity subset."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
import vae_roundtrip as standard
from fidelity import SOURCE, image_folder
from noise import model_for


class Packed(standard.GroundTruthSet):
    pixels = np.load(standard.STATISTICS_DIRECTORY / "rgb.npy", mmap_mode="r")

    def load_pixels(self, names: list[str]) -> torch.Tensor:
        """Return CUDA RGB [B,3,1024,1024] in [0,1] from the lossless mirror."""
        data = self.pixels[[int(name) for name in names]]
        return torch.from_numpy(data).cuda().permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?")
    parser.add_argument("--exclude", type=int, nargs="+", required=True)
    args = parser.parse_args()
    excluded = sorted(set(args.exclude))
    assert min(excluded) >= 0 and max(excluded) < 1000
    all_names = json.loads((standard.DATASET_DIRECTORY / "manifest.json").read_text())[
        "sample_names"
    ]
    assert len(all_names) == 1000 and all(int(name) == i for i, name in enumerate(all_names))
    names = [name for name in all_names if int(name) not in excluded]
    tag = hashlib.sha256(json.dumps(names).encode()).hexdigest()[:12]
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "filtered_axis" / f"n{len(names)}_{tag}"
    root.mkdir(parents=True, exist_ok=True)
    data = Packed(SOURCE, names)
    if not args.model:
        standard.build_fid_evaluator(data, root / "reference")
        (root / "manifest.json").write_text(json.dumps(dict(excluded=excluded, sample_names=names)))
        print("Prepared subset", root)
        return
    assert (root / "manifest.json").is_file()
    name = args.model
    assert name in ("flux2", "flux2_small") or (len(name) == 4 and name.isdigit())
    torch.manual_seed(0)
    model = model_for(name, "cuda")
    quality, per_image = standard.evaluate_roundtrip(model, data, root / "reference", None)
    folder = image_folder(name).parent
    original = json.loads((folder / "per_image.json").read_text())
    reference = json.loads((folder / "metrics.json").read_text())["quality"]
    difference = {}
    for metric in ("psnr", "mse", "ciede2000"):
        expected = np.delete(np.array(original[metric]), excluded)
        difference[metric] = float(np.abs(expected - per_image[metric]).mean())
    assert difference["psnr"] < 0.005
    results = dict(
        model=name,
        num_samples=len(names),
        excluded=excluded,
        sampler="posterior mean",
        hff=None,
        dtype="bf16",
        quality=quality,
        standard_axis=reference,
        per_image_mae=difference,
    )
    (root / f"{name}.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(
        "Filtered",
        name,
        len(names),
        quality,
        "full",
        reference["patch_fid"],
        "PSNR MAE",
        difference["psnr"],
    )


if __name__ == "__main__":
    main()
