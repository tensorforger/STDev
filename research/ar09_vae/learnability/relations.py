"""Measure geometry of training-crop tokens relative to DINOv2 and FLUX.2."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional
from transformers import Dinov2Model

from stdev.paths import MODELS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, TRAIN, cache_file, labels, pixels, unpack, write_json


def sample_indices() -> torch.Tensor:
    """Return 50 center-crop indices per training class as int64 [500]."""
    target = labels(TRAIN)
    generator = torch.Generator().manual_seed(410)
    return torch.cat(
        [
            pool[torch.randperm(len(pool), generator=generator)[:50]]
            for pool in (torch.where(target == i)[0] for i in range(10))
        ]
    )


def codes(name: str, indices: torch.Tensor) -> torch.Tensor:
    """Use CPU indices [N] to fetch standardized tokens as [N,256,32]."""
    data = torch.load(cache_file(name), weights_only=True, map_location="cpu", mmap=True)
    return unpack(data["train"][indices].float()).flatten(2).transpose(1, 2).contiguous()


def features(indices: torch.Tensor) -> torch.Tensor:
    """Get frozen DINOv2-S tokens [N,256,384] for selected training indices [N]."""
    source = MODELS_DIRECTORY / "dinov2-small"
    digest = hashlib.sha256(
        (TRAIN / "manifest.json").read_bytes()
        + indices.numpy().tobytes()
        + (source / "model.safetensors").read_bytes()
    ).hexdigest()
    path = RESULTS / "dino_train_500.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["signature"] == digest:
            return saved["features"]
    model = Dinov2Model.from_pretrained(source, local_files_only=True).eval()
    center = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    scale = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    data = pixels(TRAIN)[0]
    outputs = []
    for group in indices.split(10):
        images = (
            torch.from_numpy(np.array(data[group.numpy()], copy=True)).permute(0, 3, 1, 2).float()
            / 255
        )
        batch = functional.interpolate(images, size=224, mode="bilinear", align_corners=False)
        outputs.append(model((batch - center) / scale).last_hidden_state[:, 1:].contiguous())
    result = torch.cat(outputs)
    assert result.shape == (len(indices), 256, 384)
    torch.save(dict(features=result, signature=digest), path)
    return result


def spatial_pairs(z: torch.Tensor) -> torch.Tensor:
    """[B,256,C] spatial embeddings to [B,32640] cosine values of distinct pairs."""
    unit = functional.normalize(z, dim=-1)
    affinity = unit @ unit.transpose(1, 2)
    a, b = torch.triu_indices(256, 256, 1)
    return affinity[:, a, b].contiguous()


def compare(students: torch.Tensor, target: torch.Tensor) -> dict:
    """Compare two [B,32640] matrices of pairwise token similarities."""
    delta = (students - target).abs()
    centered = students - students.mean(1, keepdim=True)
    reference = target - target.mean(1, keepdim=True)
    correlation = functional.cosine_similarity(centered, reference, dim=1)
    return dict(
        similarity=float(students.mean()),
        std=float(students.std()),
        mean_error=float(delta.mean()),
        excess_025=float(functional.relu(delta - 0.25).mean()),
        correlation=float(correlation.mean()),
        se=float(correlation.std() / len(correlation) ** 0.5),
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    indices = sample_indices()
    targets = dict(
        dino=spatial_pairs(features(indices)), flux2=spatial_pairs(codes("flux2", indices))
    )
    print("VAE, DINO then FLUX.2 spatial similarity correlation and margin loss")
    for name in args.models:
        assert name.isalnum()
        student = spatial_pairs(codes(name, indices))
        result = {key: compare(student, target) for key, target in targets.items()}
        print(
            name,
            *[
                (round(row["correlation"], 4), round(row["excess_025"], 4))
                for row in result.values()
            ],
            flush=True,
        )
        write_json(RESULTS / name / "relations.json", result)


if __name__ == "__main__":
    main()
