"""Find possible shared photos using DINOv2 retrieval on training and Axis images."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional
from transformers import Dinov2Model

from stdev.paths import MODELS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from overlap import DATA, OUTPUT, REFERENCE

COUNT = 49691
VALIDATION = 1000
DIM = 384
SIDE = 224


def thumbnails(path: Path, target: Path) -> np.ndarray:
    """Return [N,224,224,3] RGB byte thumbnails with area reduction."""
    if not target.exists():
        values = np.load(path, mmap_mode="r")
        small = np.stack(
            [cv2.resize(x, (SIDE, SIDE), interpolation=cv2.INTER_AREA) for x in values]
        )
        temporary = target.with_suffix(".tmp.npy")
        np.save(temporary, small)
        temporary.replace(target)
    return np.load(target, mmap_mode="r")


@torch.inference_mode()
def extract(rank: int, slots: int) -> None:
    cv2.setNumThreads(1)
    model = (
        Dinov2Model.from_pretrained(MODELS_DIRECTORY / "dinov2-small", local_files_only=True)
        .requires_grad_(False)
        .eval()
    )
    center = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    scale = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    shards = [REFERENCE, *sorted(DATA.glob("*.npy"))]
    for path in shards[rank::slots]:
        tag = path.stem
        destination = OUTPUT / f"features_{tag}.npy"
        if destination.exists():
            continue
        data = thumbnails(path, OUTPUT / f"rgb_{tag}.npy")
        features = []
        for start in range(0, len(data), 16):
            pixels = (
                torch.from_numpy(data[start : start + 16].copy()).permute(0, 3, 1, 2).float() / 255
            )
            output = model((pixels - center) / scale).last_hidden_state
            cls = functional.normalize(output[:, 0], dim=-1)
            mean = functional.normalize(output[:, 1:].mean(1), dim=-1)
            features.append(torch.cat([cls, mean], dim=1) * 2**-0.5)
        result = torch.cat(features)
        assert result.shape == (len(data), DIM * 2) and torch.isfinite(result).all()
        temporary = destination.with_suffix(".tmp.npy")
        np.save(temporary, result.numpy())
        temporary.replace(destination)
        print(tag, tuple(result.shape), flush=True)


def neighbors() -> None:
    names = json.loads((DATA / "manifest.json").read_text())
    reference = torch.from_numpy(np.load(OUTPUT / f"features_{REFERENCE.stem}.npy"))
    training = torch.from_numpy(
        np.concatenate(
            [np.load(OUTPUT / f"features_{path.stem}.npy") for path in sorted(DATA.glob("*.npy"))]
        )
    )
    assert len(training) == len(names) == COUNT and len(reference) == VALIDATION
    top = (reference @ training.T).topk(10, dim=1)
    records = []
    for i, neighbors in enumerate(top.indices.tolist()):
        for j, index in enumerate(neighbors):
            records.append(
                dict(
                    axis=i,
                    index=index,
                    train=names[index],
                    rank=j + 1,
                    score=float(top.values[i, j]),
                )
            )
    records.sort(key=lambda r: r["score"], reverse=True)
    (OUTPUT / "retrieved.json").write_text(json.dumps(records, indent=2))
    print(
        "Pairs above cosine thresholds",
        [
            (t, sum(r["score"] >= t for r in records))
            for t in (0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.999)
        ],
    )
    print(records[:8])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int)
    parser.add_argument("--slots", type=int, default=4)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.rank is None:
        neighbors()
    else:
        assert 0 <= args.rank < args.slots
        extract(args.rank, args.slots)


if __name__ == "__main__":
    main()
