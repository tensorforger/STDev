"""Measure CLIP distances and zero-shot class accuracy on saved 30-minute generations."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional
from torchmetrics.image.fid import _compute_fid
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from stdev.weights import weight_path

sys.path.insert(0, str(Path(__file__).parent))
from analyze import standard_error
from common import CACHE, RESULTS, SAMPLES, TRAIN, VAE_NAMES, VALIDATION, labels, pixels, write_json

CLIP = weight_path("clip_large_14").parent
PROMPTS = (
    "a photo of a tench fish.",
    "a photo of an English springer spaniel.",
    "a photo of a cassette player.",
    "a photo of a chain saw.",
    "a photo of a church.",
    "a photo of a French horn.",
    "a photo of a garbage truck.",
    "a photo of a gas pump.",
    "a photo of a golf ball.",
    "a photo of a parachute.",
)


def input_data(name: str) -> tuple[np.ndarray, torch.Tensor]:
    """Get [3925,128,128,3] RGB bytes and [3925] class indices in 0 through 9."""
    classes = labels(VALIDATION)
    if name == "real":
        return pixels(VALIDATION)[0], classes
    if name == "train":
        training = labels(TRAIN)
        generator = torch.Generator().manual_seed(410)
        parts = []
        for category in range(10):
            candidates = torch.where(training == category)[0]
            count = int((classes == category).sum())
            parts.append(candidates[torch.randperm(len(candidates), generator=generator)[:count]])
        selected = torch.cat(parts)
        assert torch.equal(training[selected], classes)
        return pixels(TRAIN)[0, selected.numpy()], classes
    assert name in VAE_NAMES
    sample = np.load(RESULTS / name / "samples.npy", mmap_mode="r")
    target = torch.from_numpy(np.load(RESULTS / name / "labels.npy"))
    order = torch.randperm(SAMPLES, generator=torch.Generator().manual_seed(710))
    assert torch.equal(target, classes[order])
    return sample, target


def feature_file(name: str) -> Path:
    base = CACHE if name in {"real", "train"} else RESULTS / name
    return base / f"clip_large_14_{name}.pt"


@torch.inference_mode()
def extract(names: list[str], batch: int, smoke: bool) -> None:
    config = json.loads((VALIDATION / "manifest.json").read_text())
    assert config["classes"] == [
        "Tench",
        "English springer",
        "Cassette player",
        "Chain saw",
        "Church",
        "French horn",
        "Garbage truck",
        "Gas pump",
        "Golf ball",
        "Parachute",
    ]
    model = CLIPModel.from_pretrained(CLIP, local_files_only=True, dtype=torch.float32).eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
    preprocess = CLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
    text = tokenizer(list(PROMPTS), padding=True, return_tensors="pt")
    text_vectors = functional.normalize(
        model.text_projection(model.text_model(**text).pooler_output), dim=1
    )
    assert text_vectors.shape == (10, 768)
    with (CLIP / "model.safetensors").open("rb") as file:
        weights = hashlib.file_digest(file, "sha256").hexdigest()
    for name in names:
        rgb, classes = input_data(name)
        assert rgb.dtype == np.uint8 and rgb.shape == (SAMPLES, 128, 128, 3)
        if smoke:
            chosen = torch.cat([torch.where(classes == i)[0][:4] for i in range(10)])
            rgb = rgb[chosen.numpy()]
            classes = classes[chosen]
        start = time.monotonic()
        parts = []
        for offset in range(0, len(rgb), batch):
            data = torch.from_numpy(np.array(rgb[offset : offset + batch], copy=True)).permute(
                0, 3, 1, 2
            )
            prepared = preprocess(images=data, return_tensors="pt").pixel_values
            assert prepared.shape == (len(data), 3, 224, 224)
            hidden = model.vision_model(pixel_values=prepared).pooler_output
            parts.append(model.visual_projection(hidden))
        features = torch.cat(parts)
        assert features.shape == (len(classes), 768) and torch.isfinite(features).all()
        scores = functional.normalize(features, dim=1) @ text_vectors.T
        accuracy = float((scores.argmax(1) == classes).float().mean())
        print(
            name,
            len(rgb),
            round(time.monotonic() - start, 1),
            accuracy,
            float(features.norm(dim=1).mean()),
            flush=True,
        )
        if smoke:
            continue
        path = feature_file(name)
        temporary = path.with_suffix(".tmp")
        torch.save(
            dict(
                features=features,
                labels=classes,
                scores=scores,
                prompts=PROMPTS,
                samples_sha256=hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest(),
                weights_sha256=weights,
            ),
            temporary,
        )
        temporary.replace(path)


def distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Two [N,768] matrices of projected image embeddings to squared Fréchet distance."""
    left, right = a.double(), b.double()
    return float(_compute_fid(left.mean(0), torch.cov(left.T), right.mean(0), torch.cov(right.T)))


def analyze() -> None:
    groups = {
        name: torch.load(feature_file(name), map_location="cpu", weights_only=True)
        for name in ("real", "train", *VAE_NAMES)
    }
    assert len({g["weights_sha256"] for g in groups.values()}) == 1
    reference = groups["real"]["features"]
    results = {}
    baseline = groups[VAE_NAMES[0]]
    baseline_hits = (baseline["scores"].argmax(1) == baseline["labels"]).double()
    for name, row in groups.items():
        rgb, classes = input_data(name)
        assert hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest() == row["samples_sha256"]
        assert torch.equal(classes, row["labels"]) and row["prompts"] == PROMPTS
        features = row["features"]
        scores = row["scores"]
        hits = (scores.argmax(1) == classes).double()
        matched = scores.gather(1, classes[:, None])[:, 0]
        record = dict(
            fd_clip=distance(reference, features),
            unit_fd_clip=distance(
                functional.normalize(reference, dim=1), functional.normalize(features, dim=1)
            ),
            accuracy=float(hits.mean()),
            cosine=float(matched.mean()),
            per_class=[float(hits[classes == i].mean()) for i in range(10)],
        )
        if name in VAE_NAMES:
            assert torch.equal(classes, baseline["labels"])
            delta = hits - baseline_hits
            record.update(
                accuracy_delta=float(delta.mean()), accuracy_se=standard_error(delta, classes)
            )
        if name == "real":
            assert abs(record["fd_clip"]) < 1e-6 and abs(record["unit_fd_clip"]) < 1e-6
        results[name] = record
        print(name, *[round(item, 6) for item in record.values() if isinstance(item, float)])
    write_json(
        RESULTS / "clip_large_14.json",
        dict(
            weights_sha256=baseline["weights_sha256"],
            prompts=PROMPTS,
            baseline=VAE_NAMES[0],
            results=results,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", nargs="+", choices=["real", "train", *VAE_NAMES])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.extract:
        assert args.batch > 0
        extract(args.extract, args.batch, args.smoke)
    else:
        assert not args.smoke
        analyze()


if __name__ == "__main__":
    main()
