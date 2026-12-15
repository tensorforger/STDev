"""AR11 depth calibration on deterministic 4KLSDB crops, with no Axis model selection."""

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

PHASE = "ar11_ayvae"
DATA = TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k"
SIGMAS = (0.1, 0.3, 0.6, 0.9)
LAYERS = {
    "prefix": (0, 1, 2, 3),
    "edges": (0, 1, 18, 19),
    "spaced": (0, 7, 12, 19),
    "middle": (8, 9, 10, 11),
    "tail": (16, 17, 18, 19),
    "inner": (2, 7, 12, 17),
    "first": (0,),
    "last_even": (18,),
    "middle_even": (10,),
}


def images(count: int, side: int, seed: int) -> tuple[torch.Tensor, ...]:
    """Normalized source [N,32,h,h], base and residual [N,32,2h,2h], FP32 CPU."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(20000, size=count, replace=False)
    starts = rng.integers(0, (64 - side) // 8 + 1, size=(count, 2)) * 8

    def crop(name: str, factor: int) -> torch.Tensor:
        """Training codes [N,32,h×factor,h×factor] FP32 CPU."""
        shards = [np.load(DATA / f"{name}_{i:03d}.npy", mmap_mode="r") for i in range(32)]
        crops = []
        for index, (y, x) in zip(indices, starts):
            image = shards[index // 629][index % 629]
            crops.append(
                image[:, y * factor : (y + side) * factor, x * factor : (x + side) * factor]
            )
        return torch.from_numpy(np.stack(crops)).float()

    table = load_file(DATA / "low.safetensors")
    source = (crop("low", 1) - table["center"]) / table["scale"]
    base = functional.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
    clean = (crop("ay", 2) - table["center"] - base * table["scale"]) / table["residual"]
    return source, base, clean


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--side", type=int, default=16, choices=(16, 32, 64))
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=112)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prune", action="store_true")
    arguments = parser.parse_args()
    start = time.monotonic()
    name = f"run_{arguments.run}"
    run = load_run(RESEARCH_DIRECTORY / PHASE / "runs" / f"{name}.py")
    module = sys.modules[name]
    checkpoint = (
        run.directory(arguments.smoke) / "checkpoints" / (arguments.checkpoint + ".safetensors")
    )
    model = module.Network(module.DEPTH)
    model.load_state_dict(load_file(checkpoint))
    model.eval()
    blocks = model.blocks
    variants = {"full": tuple(range(len(blocks)))}
    if arguments.prune:
        assert len(blocks) == 20
        variants.update(LAYERS)
    elif len(blocks) == 20:
        variants.update(prefix=LAYERS["prefix"], first=LAYERS["first"])
    inputs = images(arguments.count, arguments.side, arguments.seed)
    random = torch.Generator().manual_seed(arguments.seed)
    errors = {key: [] for key in variants}
    agreement = {key: [] for key in variants}
    for source, base, clean in zip(*(tensor.split(4) for tensor in inputs)):
        features = model.source_encoder(source)
        noise = torch.randn(clean.shape, generator=random)
        target = noise - clean
        for position, time_value in enumerate(SIGMAS):
            sigma = torch.full((len(source),), time_value)
            samples = clean.lerp(noise, time_value)
            for key, selection in variants.items():
                model.blocks = torch.nn.ModuleList(blocks[index] for index in selection)
                velocity = model.velocity(samples, sigma, features, base)
                if key == "full":
                    full = velocity
                for table, comparison in ((errors, target), (agreement, full)):
                    if position == 0:
                        table[key].append([])
                    table[key][-1].append((velocity - comparison).square().mean((1, 2, 3)))

    def by_sigma(values: list[list[torch.Tensor]]) -> np.ndarray:
        """List of FP32 [batch] errors by noise level to [N,4] NumPy errors."""
        return torch.cat([torch.stack(group, dim=1) for group in values]).numpy()

    result = dict(
        settings=vars(arguments),
        sigmas=SIGMAS,
        layers=variants,
        mse={key: by_sigma(value).tolist() for key, value in errors.items()},
        disagreement={key: by_sigma(value).tolist() for key, value in agreement.items()},
        seconds=time.monotonic() - start,
    )
    for key in variants:
        matrix = by_sigma(errors[key])
        print(key, f"{matrix.mean():.5f}", matrix.mean(0).round(5), flush=True)
    print("seconds", result["seconds"], flush=True)
    if not arguments.smoke:
        location = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "velocity" / name
        location.mkdir(exist_ok=True, parents=True)
        suffix = f"{arguments.checkpoint}_{arguments.count}_{arguments.side}_{arguments.seed}"
        (location / f"{suffix}.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
