"""Check 4KLSDB RGB duplicates and similarity to Axis including horizontal mirrors."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from stdev.paths import BENCHMARK_DATA_DIRECTORY, TRAINING_DATA_DIRECTORY
from stdev.pipelines.vae.producer import thumbnail


def describe(image: np.ndarray) -> tuple[str, np.ndarray]:
    return hashlib.sha256(image).hexdigest(), thumbnail(image)


def main() -> None:
    cv2.setNumThreads(1)
    directory = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k"
    axis = np.load(BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae" / "rgb.npy", mmap_mode="r")
    manifest = json.loads((directory / "manifest.json").read_text())[:20000]
    assert len(axis) == 1000 and len(manifest) == 20000
    with ThreadPoolExecutor(12) as workers:
        references = list(workers.map(describe, axis))
        thumbnails = np.stack([pair[1] for pair in references])
        features = np.concatenate((thumbnails, thumbnails[:, :, ::-1])).reshape(2000, -1)
        hashes = []
        similarities = []
        for index in range(32):
            images = np.load(directory / f"{index:03d}.npy", mmap_mode="r")[: 20000 - len(hashes)]
            pairs = list(workers.map(describe, images))
            hashes.extend(key for key, _ in pairs)
            matrix = np.stack([image.flatten() for _, image in pairs]) @ features.T
            similarities.extend(matrix.max(axis=1).tolist())
    assert len(hashes) == 20000 and not set(hashes).intersection(key for key, _ in references)
    report = dict(
        unique=len(set(hashes)),
        maximum=max(similarities),
        flagged=[name for name, value in zip(manifest, similarities) if value >= 0.975],
        digest=hashlib.sha256("".join(hashes).encode()).hexdigest(),
    )
    print(report)
    (directory / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
