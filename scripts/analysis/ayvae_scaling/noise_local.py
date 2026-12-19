"""Collect paired noise, error and finite-difference sensitivity maps on Axis crops."""

import argparse
import runpy
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor
from stdev.pipelines.ayvae.pretrain.config import AXIS
from stdev.pipelines.ayvae.pretrain.selection import FOCUS
from stdev.pipelines.ayvae.sampling import sample
from stdev.training.run_paths import training_run_paths


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    seed = parser.parse_args().seed
    cv2.setNumThreads(1)
    root = ANALYSIS_OUTPUTS_DIRECTORY / "q008" / "local" / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    transform = runpy.run_path(str(Path(__file__).with_name("initial_noise.py")))["transform"]
    run = training_run_paths("ayvae_noise_v1_endpoint")
    predictor = Predictor(run.snapshots / "final.safetensors", "raw")
    indices = list(FOCUS)
    for start in range(0, len(indices), 8):
        batch = indices[start : start + 8]
        shape = (len(batch), 48, 128, 128)
        generator = torch.Generator(device="cuda").manual_seed(80000 + seed * 1000 + start)
        noise = torch.randn(shape, device="cuda", generator=generator)
        original = noise.clone()
        directions = [torch.randn(shape, device="cuda", generator=generator) for _ in range(2)]

        def evaluate(field: torch.Tensor) -> torch.Tensor:
            """Initial Gaussian-like field [B,48,128,128] to RGB crops [B,3,256,256], unclamped."""
            predictor.sampler = partial(sample, initial_noise=lambda _: field.clone())
            images = predictor(torch.tensor(batch)).float().cpu()
            return torch.stack(
                [
                    image[:, y - 128 : y + 128, x - 128 : x + 128]
                    for image, (_, x, y) in zip(images, [FOCUS[i] for i in batch], strict=True)
                ]
            )

        maps = {}
        for mode in ("normal", "clip", "matched", "unitclip", "sphere", "cool", "uniform"):
            maps[mode] = evaluate(transform(noise, mode)).clamp(0, 1)
        sensitivity = (
            sum(
                ((evaluate(noise + 0.05 * d) - evaluate(noise - 0.05 * d)) / 0.1).square().mean(1)
                for d in directions
            )
            / 2
        )
        assert torch.equal(original, noise)
        magnitude = noise.abs().amax(1).cpu()
        power = noise.square().mean(1).cpu()
        for j, index in enumerate(batch):
            _, x, y = FOCUS[index]
            truth = cv2.imread(str(AXIS / "ground_truth" / f"{index:04d}.png"))[
                y - 128 : y + 128, x - 128 : x + 128
            ]
            target = torch.from_numpy(truth.copy()).flip(2).permute(2, 0, 1).float() / 255
            gray = cv2.cvtColor(truth, cv2.COLOR_BGR2GRAY).astype(np.float32)
            grad = np.hypot(*np.gradient(gray))
            edges = torch.from_numpy(grad >= np.quantile(grad, 0.8))
            values = {}
            for mode, prediction in maps.items():
                pixels = prediction[j]
                mse = (pixels - target).square().mean(0)
                values[mode] = mse.numpy()
                if mode == "normal":
                    cv2.imwrite(
                        str(root / f"{index:04d}.png"),
                        (pixels * 255).round().byte().permute(1, 2, 0).flip(2).numpy(),
                    )
            for key, field in (("peak", magnitude), ("power", power)):
                values[key] = functional.interpolate(
                    field[j, None, None], scale_factor=8, mode="nearest"
                )[0, 0, y - 128 : y + 128, x - 128 : x + 128].numpy()
            assert abs(float(values["power"].mean()) - 1) < 0.045
            assert np.allclose(
                values["power"],
                original[j]
                .square()
                .mean(0)
                .cpu()
                .numpy()[
                    np.arange(y - 128, y + 128)[:, None] // 8,
                    np.arange(x - 128, x + 128)[None, :] // 8,
                ],
                atol=1e-5,
            )
            np.savez_compressed(
                root / f"{index:04d}.npz",
                edges=edges.numpy(),
                sensitivity=sensitivity[j].numpy(),
                **values,
            )
            with np.load(root / f"{index:04d}.npz") as stored:
                assert np.array_equal(stored["power"], values["power"])
                assert np.array_equal(stored["normal"], values["normal"])
        print(seed, start, flush=True)


if __name__ == "__main__":
    main()
