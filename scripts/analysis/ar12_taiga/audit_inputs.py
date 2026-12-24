"""Independently recheck both native training manifests against Axis and the unused photo split."""

import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.pipelines.vae.producer import thumbnail

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from benchmark import AXIS, DIGEST

BASE = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
SECONDARY = BENCHMARK_DATA_DIRECTORY / "taiga_holdout_4klsdb_1k"


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def digest(image: np.ndarray) -> str:
    return hashlib.sha256(image).hexdigest()


def edges(pixels: np.ndarray) -> np.ndarray:
    """Gradients of the image center at a finer scale for checking similar thumbnails."""
    height, width, _ = pixels.shape
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = pixels[top : top + side, left : left + side]
    small = cv2.resize(square, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gradient = np.stack([cv2.Sobel(gray, cv2.CV_32F, *pair) for pair in [(1, 0), (0, 1)]])
    return gradient / max(float(np.linalg.norm(gradient)), 1e-6)


def example(image: np.ndarray) -> tuple[str, np.ndarray]:
    return digest(image), thumbnail(image)


def load_images(h3: dict, flux: dict, teachers: set[str]) -> np.ndarray:
    """Require identical row order and original RGB digest for both encoders and Ay."""
    if h3 | {"native": flux["native"]} != flux:
        raise ValueError(h3["rgb"])
    folder = TRAINING_DATA_DIRECTORY
    targets = np.load(folder / h3["rgb"], mmap_mode="r")
    inputs = [
        ("h3", h3["native"], 24, 16),
        ("flux", flux["native"], 32, 8),
        ("ay", h3["ay"], 32, 8),
    ]
    count = read((folder / h3["native"]).with_suffix(".json"))["outputs"][0]
    targets = targets[:count]
    rows = h3["rows"]
    if (
        len(set(rows)) != len(rows)
        or min(rows) < 0
        or max(rows) >= count
        or targets.dtype != np.uint8
    ):
        raise ValueError(h3["rgb"])
    n, height, width, channels = targets.shape
    fingerprint = digest(targets)
    if channels != 3 or n != count:
        raise ValueError(targets.shape)
    for name, filename, depth, stride in inputs:
        path = folder / filename
        meta = read(path.with_suffix(".json"))
        data = np.load(path, mmap_mode="r")
        if name == "ay":
            teachers.add(meta["teacher_sha256"])
        if (
            meta["sha256"] != fingerprint
            or list(data.shape) != meta["outputs"]
            or data.dtype != np.float16
            or data.shape != (count, depth, height // stride, width // stride)
        ):
            raise ValueError(path)
    return targets


def verify(pool: ThreadPoolExecutor) -> dict:
    """Hash every eligible frame and compare mirrored luminance thumbnails and strong matches."""
    evaluation = {}
    fingerprints = {}
    blocked = set()
    all_thumbnails = []
    for folder, expected in (
        (AXIS, DIGEST),
        (SECONDARY, read(SECONDARY / "manifest.json")["sha256"]),
    ):
        targets = np.load(folder / "rgb.npy", mmap_mode="r")
        if digest(targets) != expected or targets.shape != (1000, 1024, 1024, 3):
            raise ValueError(folder)
        evaluation[folder.name] = targets
        fingerprints[folder.name] = expected
        hashes, images = zip(*pool.map(example, targets), strict=True)
        if set(hashes) & blocked:
            raise ValueError("Repeated image between evaluation sets")
        blocked.update(hashes)
        thumbnails = np.stack(images)
        all_thumbnails.extend([thumbnails, thumbnails[:, :, ::-1]])
    reference = np.concatenate(all_thumbnails).reshape(4000, -1)
    h3, flux = (read(BASE / "adaptation" / f"{source}.json") for source in ("h3", "flux"))
    if h3["mix"] != flux["mix"]:
        raise ValueError("Different mixtures")
    counts = Counter()
    peaks = {name: {} for name in evaluation}
    candidates = []
    teachers = set()
    seen = set()
    order = hashlib.sha256()
    for left, right in zip(h3["shards"], flux["shards"], strict=True):
        rgb = load_images(left, right, teachers)
        rows = left["rows"]
        keys, arrays = zip(*pool.map(example, (rgb[i] for i in rows)), strict=True)
        if set(keys) & blocked:
            raise ValueError(f"Exact evaluation match in {left['rgb']}")
        order.update("".join(keys).encode())
        seen.update(keys)
        counts[left["source"]] += len(rows)
        similarities = np.stack(arrays).reshape(len(rows), -1) @ reference.T
        for index, (name, frames) in enumerate(evaluation.items()):
            match = similarities[:, 2000 * index : 2000 * (index + 1)]
            maximum = float(match.max())
            best = peaks[name].get(left["source"], 0.0)
            peaks[name][left["source"]] = max(maximum, best)
            for i, j in zip(*np.nonzero(match >= 0.95), strict=True):
                reference_index = int(j % 1000)
                image = frames[reference_index]
                if j >= 1000:
                    image = image[:, ::-1]
                correlation = (edges(image) * edges(rgb[rows[i]])).sum()
                candidates.append(
                    dict(
                        path=left["rgb"],
                        row=rows[i],
                        name=name,
                        reference=reference_index,
                        flipped=bool(j >= 1000),
                        similarity=float(match[i, j]),
                        gradient=float(correlation),
                    )
                )
    if len(teachers) != 1 or sum(counts.values()) != 64904:
        raise ValueError((teachers, counts))
    return dict(
        evaluation_sha256=fingerprints,
        rgb_count=counts,
        shards=len(h3["shards"]),
        unique=len(seen),
        eligible_sha256=order.hexdigest(),
        ay_sha256=teachers.pop(),
        peak=peaks,
        exact_collisions=0,
        candidates=candidates,
    )


def main() -> None:
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        result = verify(pool)
    path = BASE / "input_audit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path, result["rgb_count"], result["peak"], len(result["candidates"]), "candidates")


if __name__ == "__main__":
    main()
