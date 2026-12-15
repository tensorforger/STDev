"""Revert parts of a fitted translator to the upscaler and measure full-frame velocity errors."""

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = "ar11_ayvae"
ROOT = RESEARCH_DIRECTORY / PHASE / "runs"
sys.path.insert(0, str(ROOT.parent))
from interface import DATA, Pairs

SEED = 717
TIMES = (0.1, 0.3, 0.6, 0.9)
VARIANTS = (
    "all",
    "boundaries",
    "first_four",
    "last_four",
    "edges",
    "middle",
    "modulation",
    "attention",
    "feed_forward",
    "no_modulation",
)


def component(name: str) -> str:
    if name.startswith("conditioning.") or ".modulation." in name:
        return "modulation"
    if not name.startswith("blocks."):
        return "boundaries"
    if ".feed_forward" in name:
        return "feed_forward"
    return "attention"


def keep(name: str, variant: str) -> bool:
    """Keep the trained parameter when true. Revert to pretraining otherwise."""
    group = component(name)
    if variant == "all" or group == "boundaries":
        return True
    if variant == "boundaries":
        return False
    if variant == "no_modulation":
        return group != "modulation"
    if variant in ("modulation", "attention", "feed_forward"):
        return group == variant
    if name.startswith("conditioning."):
        return False
    index = int(name.split(".")[1])
    if variant == "edges":
        return index < 2 or index >= 10
    if variant == "middle":
        return 2 <= index < 10
    if variant == "first_four":
        return index < 4
    if variant == "last_four":
        return index >= 8
    raise ValueError(variant)


def batch(source: str, count: int) -> tuple[torch.Tensor, ...]:
    """Full-frame CPU [B,C,H,W] sources, [B,32,128,128] base, samples and targets, and [B] sigmas."""
    pairs = Pairs(source, SEED)
    indices = pairs.random.choice(20000, count, replace=False)

    def read(name: str) -> torch.Tensor:
        """Return full raw [B,C,H,W] cached posterior means as CPU FP32."""
        arrays = pairs.arrays[name]
        return torch.from_numpy(np.stack([arrays[i // 629][i % 629] for i in indices])).float()

    table = load_file(DATA / f"{source}.safetensors")
    inputs = read(source)
    raw = functional.conv2d(inputs, table["kernel"], table["bias"], padding=1)
    if source == "qwen":
        raw = functional.pixel_shuffle(raw, 2)
    normalized = (inputs - table["source_center"]) / table["source_scale"]
    base = (raw - table["center"]) / table["scale"]
    residual = (read("ay") - table["center"] - base * table["scale"]) / table["residual"]
    sigmas = torch.tensor(TIMES).repeat(count // len(TIMES))
    noise = torch.randn(residual.shape, generator=torch.Generator().manual_seed(SEED))
    samples = residual.lerp(noise, sigmas[:, None, None, None])
    return normalized, base, samples, noise - residual, sigmas


def differences(state: dict[str, torch.Tensor], parent: dict[str, torch.Tensor]) -> dict:
    """Relative weight change for matching block tensors in twelve pretrained layers."""
    rows = {}
    for layer in range(12):
        row = {}
        for group in ("modulation", "attention", "feed_forward"):
            names = [
                name
                for name in state
                if name.startswith(f"blocks.{layer}.") and component(name) == group
            ]
            energy = sum(parent[name].double().square().sum() for name in names)
            delta = sum((state[name].double() - parent[name]).square().sum() for name in names)
            row[group] = float((delta / energy).sqrt())
        rows[layer] = row
    return rows


@torch.no_grad()
def evaluate(name: str, count: int) -> None:
    start = time.monotonic()
    run = load_run(ROOT / f"run_{name}.py")
    module = sys.modules[run.get_name()]
    files = [
        module.directory(parent) / "checkpoints" / "model.safetensors"
        for parent in (module.PARENT, run.get_name())
    ]
    parent, state = map(load_file, files)
    network = module.Network(module.DEPTH).eval()
    network.load_state_dict(state)
    source, base, samples, velocity, sigmas = batch(run.source, count)
    features = torch.cat([network.source_encoder(x) for x in source.split(2)])
    weights = differences(state, parent)
    observations = {}
    baseline = None
    for variant in VARIANTS:
        values = {key: value if keep(key, variant) else parent[key] for key, value in state.items()}
        network.load_state_dict(values)
        predictions = torch.cat(
            [
                network.velocity(x, t, f, b)
                for x, t, f, b in zip(
                    samples.split(2), sigmas.split(2), features.split(2), base.split(2), strict=True
                )
            ]
        )
        if baseline is None:
            baseline = predictions
        loss = (predictions - velocity).square().mean((1, 2, 3))
        drift = (predictions - baseline).square().mean((1, 2, 3))
        records = dict(
            parameters=sum(p.numel() for k, p in network.named_parameters() if keep(k, variant)),
            mse=loss.mean().item(),
            paired_mse=drift.mean().item(),
            per_image=loss.tolist(),
            per_time=loss.reshape(-1, len(TIMES)).mean(0).tolist(),
        )
        observations[variant] = records
    folder = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "transfer_blocks"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"{name}_{count}.json"
    record = dict(
        run=name,
        source=run.source,
        seed=SEED,
        count=count,
        times=TIMES,
        parent=module.PARENT,
        hashes=[hashlib.sha256(file.read_bytes()).hexdigest() for file in files],
        changes=weights,
        variants=observations,
        seconds=time.monotonic() - start,
    )
    file.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(
        name,
        round(record["seconds"], 2),
        {v: round(row["mse"], 4) for v, row in observations.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("0016", "0018", "0019"))
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    if args.count < len(TIMES) or args.count % len(TIMES):
        parser.error("Use a positive multiple of four images")
    evaluate(args.run, args.count)


if __name__ == "__main__":
    main()
