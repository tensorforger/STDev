"""Reproduce the decoder initialization on a new latent space using RGB training pairs only."""

import argparse
import json
import sys

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import TEACHER
from stdev.pipelines.ayvae.translator import align
from stdev.pipelines.taiga.alignment import LinearAlignment
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from conditioned_v1 import alignment
from photos import RGB, TAIGA

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment"


def test() -> None:
    """Recover known affine mappings including the ordering of the four subpixel phases."""
    torch.manual_seed(712)
    torch.set_num_threads(3)
    for channels, factor in ((24, 2), (32, 1), (16, 1)):
        native = torch.randn(12, channels, 24, 32)
        weights = torch.randn(32 * factor**2, channels, 3, 3) * 0.02
        bias = torch.randn(len(weights)) * 0.15
        target = functional.pixel_shuffle(
            functional.conv2d(native, weights, bias, padding=1), factor
        )
        estimator = LinearAlignment(channels, factor, "cpu")
        for x, y in zip(native.split(4), target.split(4), strict=True):
            estimator.add(x, y, stride=2)
        stats = estimator.solve(regularization=0)
        predicted = align(native, stats) * stats["scale"] + stats["center"]
        torch.testing.assert_close(predicted, target, atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(
            stats["center"].flatten(),
            target.reshape(len(native), 32, 24, factor, 32, factor)[:, :, ::2, :, ::2, :].mean(
                (0, 2, 3, 4, 5)
            ),
            atol=3e-6,
            rtol=1e-5,
        )
        print("mapping", channels, factor, "max error", float((predicted - target).abs().max()))


def fit(count: int) -> None:
    """Use the same training images for both fits. Reserve another 64 for the reconstruction check."""
    pairs = json.loads((TAIGA / "index.json").read_text())[: count + 64]
    if len(pairs) != count + 64 or not 32 <= count <= 4096:
        raise ValueError(count)
    rgb = SteppeRGBAVAE(TEACHER).model.rgb
    del rgb.decoder
    estimators = {
        key: LinearAlignment(inputs, factor, "cuda")
        for key, inputs, factor in [("h3", 24, 2), ("flux", 32, 1)]
    }
    references = {key: {k: v.cuda() for k, v in alignment(key).items()} for key in estimators}
    fitted = {}
    errors = {key: torch.zeros(2, device="cuda", dtype=torch.float64) for key in estimators}
    cache = {}

    def batch(key: str, start: int, stop: int) -> torch.Tensor:
        """Read [B,H,W,3] RGB bytes or [B,C,h,w] native FP16 means as FP32 CUDA."""
        values = []
        for shard, row in pairs[start:stop]:
            path = RGB / f"{shard:03d}.npy" if key == "rgb" else TAIGA / f"{key}_{shard:03d}.npy"
            if path not in cache:
                cache[path] = np.load(path, mmap_mode="r")
            values.append(cache[path][row])
        return torch.as_tensor(np.stack(values), device="cuda", dtype=torch.float32)

    OUTPUT.mkdir(exist_ok=True, parents=True)
    for testing, begin, end in ((False, 0, count), (True, count, count + 64)):
        for i in range(begin, end, 4):
            limit = min(end, i + 4)
            pixels = batch("rgb", i, limit).permute(0, 3, 1, 2) / 255.0
            target = rgb.encode(pixels)[:, :, 0]
            for key, estimator in estimators.items():
                native = batch(key, i, limit)
                if testing:
                    for index, stats in enumerate((references[key], fitted[key])):
                        projected = align(native, stats) * stats["scale"] + stats["center"]
                        errors[key][index] += (projected - target).square().mean() * (limit - i)
                else:
                    estimator.add(native, target)
        if not testing:
            for key, estimator in estimators.items():
                stats = estimator.solve()
                fitted[key] = stats
                save_file(
                    {k: v.cpu() for k, v in stats.items()}, OUTPUT / f"{key}_{count}.safetensors"
                )
    report = dict(
        calibration=count,
        check=64,
        rmse_reference_then_fit={k: (v / 64).sqrt().tolist() for k, v in errors.items()},
    )
    (OUTPUT / f"check_{count}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--count", type=int, default=512)
    args = parser.parse_args()
    if args.test:
        test()
    else:
        fit(args.count)


if __name__ == "__main__":
    main()
