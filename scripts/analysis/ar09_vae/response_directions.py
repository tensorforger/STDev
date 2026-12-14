"""Audit paired 4KLSDB edits and compare their spatial structure to actual held-out Steppe errors."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.paths import TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from response_controls import ROOT, digest, write_json
from response_perturb import EXPERIMENT, OUTPUT, parts, read, scales

DATA = TRAINING_DATA_DIRECTORY / "ar09_responses_0133"


def describe(
    high: torch.Tensor, low: torch.Tensor, other: torch.Tensor, spread: torch.Tensor
) -> dict:
    """Compare raw [B,32,128,128] code pairs against [B,32,64,64] conditions, with [1,32,1,1] channel SD."""
    reference = (
        high - functional.interpolate(low, scale_factor=2, mode="bilinear", align_corners=False)
    ) / spread
    change = (other - high) / spread
    cells = change.square().mean(1).flatten(1)
    hot = reference.square().mean(1).flatten(1).topk(round(cells.shape[1] / 10)).indices
    energy = cells.mean(1)
    total = cells.sum(1)
    old = reference.square().mean((1, 2, 3))
    after = (reference + change).square().mean((1, 2, 3))
    roughness = torch.stack(
        [change.diff(dim=axis).square().mean((1, 2, 3)) for axis in (2, 3)]
    ).mean(0)
    return dict(
        rms=energy.sqrt().tolist(),
        roughness=(roughness / (2 * energy)).sqrt().tolist(),
        correlation=((change * reference).mean((1, 2, 3)) / (energy * old).sqrt()).tolist(),
        residual=(after / old).sqrt().tolist(),
        top_fraction=(cells.topk(hot.shape[1]).values.sum(1) / total).tolist(),
        hot_fraction=(cells.gather(1, hot).sum(1) / total).tolist(),
    )


def statistics(records: list[dict], stride: int, offset: int) -> dict:
    return {
        k: float(np.mean([v for item in records for v in item[k]][offset::stride]))
        for k in records[0]
    }


@torch.no_grad()
def main() -> None:
    start = time.monotonic()
    manifest = read(DATA / "manifest.json")
    source = manifest["source"]
    high, low = EXPERIMENT.maps(False)
    _, spread, _ = scales(EXPERIMENT.statistics(), "cpu")
    verified = 0
    modes = {"steppe": [], "white": []}
    errors = []
    for shard in manifest["shards"]:
        k = shard["index"]
        folder = DATA / f"{k:03d}"
        for filename, checksum in shard["files"].items():
            assert digest(folder / filename) == checksum
            verified += 1
        rows = source["indices"][k * 32 : (k + 1) * 32]
        h = torch.from_numpy(high[rows]).float()
        l = torch.from_numpy(low[rows]).float()
        magnitude = []
        for mode, group in modes.items():
            z = (
                torch.from_numpy(np.load(folder / f"{mode}_z.npy", mmap_mode="c"))
                .permute(0, 3, 1, 2)
                .float()
            )
            magnitude.append((z - h).square().mean((2, 3)).sqrt())
            group.append(describe(h, l, z, spread))
        diff = (magnitude[0] - magnitude[1]).abs()
        torch.testing.assert_close(*magnitude, rtol=3e-4, atol=2e-5)
        errors.append(float(diff.max()))
    assert verified == 640
    summary = {}
    for mode, items in modes.items():
        for j, sigma in enumerate(source["sigmas"]):
            summary[f"{mode}_{sigma}"] = statistics(items, 4, j)
    info = read(OUTPUT / "data.json")
    heldout = {"full": [], "white_full": []}
    for i in range(0, len(info["rows"]), 4):
        item = parts(i, info)
        for k, group in heldout.items():
            group.append(describe(item["clean"], item["low"], item[k], spread))
    for mode, items in heldout.items():
        summary[mode] = statistics(items, 1, 0)
    for k, data in summary.items():
        print(k, *(round(v, 5) for v in data.values()), flush=True)
    elapsed = time.monotonic() - start
    print(
        "verified files",
        verified,
        "max absolute RMS difference",
        max(errors),
        "seconds",
        round(elapsed, 1),
        flush=True,
    )
    write_json(ROOT / "cache_manifest.json", manifest)
    write_json(
        ROOT / "structure.json",
        dict(
            settings=source,
            files=verified,
            max_error=max(errors),
            summary=summary,
            training=modes,
            evaluation=heldout,
            seconds=elapsed,
        ),
    )


if __name__ == "__main__":
    main()
