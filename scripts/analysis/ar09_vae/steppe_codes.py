"""Replay the unchanged 120-minute Steppe sampler in full Axis batches for decoder comparisons."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.benchmark.image_quality import QUALITY_BATCH_SIZE
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
from protocol import (
    ARCHITECTURE,
    Experiment,
    architecture,
    file_digest,
    scales,
    set_residual_scale,
    write_json,
)

ROOT = BENCHMARK_CACHE_DIRECTORY / "ar09_steppe_predictions"
COUNT = 1000
SHAPE = (COUNT, 32, 128, 128)


def checkpoint(experiment: Experiment) -> tuple[Path, dict]:
    """Cross-check the benchmark against the exact trained sampler and VAE."""
    result = experiment.output / "benchmark"
    weights = experiment.output / "model.safetensors"
    trained = json.loads((experiment.output / "train.json").read_text())
    assert trained["statistics"] == experiment.statistics()
    controls = trained["controls"]
    assert file_digest(ARCHITECTURE) == controls["architecture"]
    record = json.loads((result / "metrics.json").read_text())["settings"]
    assert record["controls"] == controls and record["weights"] == file_digest(weights)
    assert record["minute"] == 120 and record["num_samples"] == COUNT
    assert record["vae"] == record["decoder"] == experiment.name
    assert not record["smoke"] and not record["hff"]
    assert record["seed"] == 0 and record["steps"] == 30 and record["sampler"] == "Euler"
    assert record["shift"] == 2 and record["temperature"] == 1 and QUALITY_BATCH_SIZE == 8
    return weights, record


def gather(experiment: Experiment) -> None:
    """Allocate a fresh prediction cache for one fixed upscaler."""
    _, record = checkpoint(experiment)
    ROOT.mkdir(parents=True, exist_ok=True)
    file = ROOT / f"{experiment.name}.partial.npy"
    assert not file.exists()
    np.lib.format.open_memmap(file, mode="w+", dtype=np.float32, shape=SHAPE)
    write_json(ROOT / f"{experiment.name}.partial.json", record)


def archived(experiment: Experiment) -> dict:
    return torch.load(
        experiment.output / "benchmark" / "predictions.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )


@torch.no_grad()
def replay(experiment: Experiment, rank: int, ranks: int, smoke: bool) -> None:
    start = time.monotonic()
    weights, metadata = checkpoint(experiment)
    stats = experiment.statistics()
    module, run = architecture()
    set_residual_scale(module, stats)
    center, spread, _ = scales(stats, "cuda")
    model = module.build_model()
    model.load_state_dict(load_file(weights))
    run.model = model.to("cuda", module.INFERENCE_DTYPE).eval().requires_grad_(False)
    high, low = (torch.from_numpy(a) for a in experiment.maps(True))
    scores = json.loads((experiment.output / "benchmark" / "per_image.json").read_text())
    known = archived(experiment)
    if not smoke:
        assert json.loads((ROOT / f"{experiment.name}.partial.json").read_text()) == metadata
        destination = np.load(ROOT / f"{experiment.name}.partial.npy", mmap_mode="r+")
        assert destination.shape == SHAPE and destination.dtype == np.float32
    assert 0 <= rank < ranks
    batches = [0] if smoke else range(rank, COUNT // QUALITY_BATCH_SIZE, ranks)
    checked = 0
    for i in batches:
        rows = torch.arange(i * QUALITY_BATCH_SIZE, (i + 1) * QUALITY_BATCH_SIZE)
        source = low[rows].cuda()
        codes = run.upscale((source.float() - center) / spread) * spread + center
        error = codes - high[rows].cuda()
        for key, delta in (
            ("latent_mse_hr", error),
            ("standardized_latent_mse_hr", error / spread),
        ):
            expected = np.array(scores[key])[rows.numpy()]
            np.testing.assert_array_equal(expected, delta.square().mean((1, 2, 3)).cpu().numpy())
        raw = codes.cpu()
        for j, index in enumerate(rows.tolist()):
            if index in known["indices"]:
                torch.testing.assert_close(
                    raw[j], known["predicted"][known["indices"].index(index)], atol=0, rtol=0
                )
                checked += 1
        if not smoke:
            destination[rows.numpy()] = raw.numpy()
    if not smoke:
        destination.flush()
    print(
        experiment.name,
        rank,
        len(batches),
        "batches",
        checked,
        "exact codes",
        round(time.monotonic() - start, 1),
        "seconds",
        flush=True,
    )


def finish(experiment: Experiment) -> None:
    """Seal the cache after independent error checks over every photo."""
    _, record = checkpoint(experiment)
    assert record == json.loads((ROOT / f"{experiment.name}.partial.json").read_text())
    path = ROOT / f"{experiment.name}.partial.npy"
    raw = torch.from_numpy(np.load(path, mmap_mode="c"))
    known = archived(experiment)
    torch.testing.assert_close(raw[known["indices"]], known["predicted"], rtol=0, atol=0)
    high = torch.from_numpy(experiment.maps(True)[0])
    errors = (raw - high).square().mean((1, 2, 3))
    scores = json.loads((experiment.output / "benchmark" / "per_image.json").read_text())
    np.testing.assert_allclose(errors.numpy(), scores["latent_mse_hr"], rtol=2e-6, atol=0)
    cache_sha = file_digest(path)
    path.replace(ROOT / f"{experiment.name}.npy")
    write_json(ROOT / f"{experiment.name}.json", dict(settings=record, sha256=cache_sha))
    print(experiment.name, cache_sha, flush=True)


def codes(experiment: Experiment) -> torch.Tensor:
    """Read verified raw float32 [1000,32,128,128] Steppe means in Axis order."""
    _, record = checkpoint(experiment)
    identity = json.loads((ROOT / f"{experiment.name}.json").read_text())
    path = ROOT / f"{experiment.name}.npy"
    assert identity["settings"] == record and identity["sha256"] == file_digest(path)
    values = torch.from_numpy(np.load(path, mmap_mode="c"))
    assert values.dtype == torch.float32 and values.shape == SHAPE
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("mode", choices=("create", "replay", "smoke", "finish", "check"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    experiment = Experiment(args.name, False)
    if args.mode == "create":
        gather(experiment)
    elif args.mode == "finish":
        finish(experiment)
    elif args.mode == "check":
        print(checkpoint(experiment)[1]["weights"])
    else:
        replay(experiment, args.rank, args.ranks, args.mode == "smoke")


if __name__ == "__main__":
    main()
