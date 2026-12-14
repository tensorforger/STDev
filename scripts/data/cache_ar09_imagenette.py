"""Pack fixed Imagenette train views and an independent 128 px validation reference."""

import hashlib
import json
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from stdev.data.image_tools import crop_maximal_rectangle, cv2_to_np
from stdev.paths import BENCHMARK_DATA_DIRECTORY, SOURCES_DIRECTORY, TRAINING_DATA_DIRECTORY

NAMES = {
    "n01440764": "Tench",
    "n02102040": "English springer",
    "n02979186": "Cassette player",
    "n03000684": "Chain saw",
    "n03028079": "Church",
    "n03394916": "French horn",
    "n03417042": "Garbage truck",
    "n03425413": "Gas pump",
    "n03445777": "Golf ball",
    "n03888257": "Parachute",
}
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
DIGEST = "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5"
ARCHIVE = SOURCES_DIRECTORY / "imagenette2-160" / "archive.tgz"
TRAIN = TRAINING_DATA_DIRECTORY / "ar09_imagenette_128"
VAL = BENCHMARK_DATA_DIRECTORY / "ar09_imagenette_128"
SIDE = 128


def records() -> dict[str, list[tuple[str, bytes]]]:
    """Read only regular JPEG members in the two official splits."""
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        temporary = ARCHIVE.with_suffix(".part")
        urllib.request.urlretrieve(URL, temporary)
        temporary.replace(ARCHIVE)
    with ARCHIVE.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == DIGEST
    splits = {"train": [], "val": []}
    with tarfile.open(ARCHIVE) as archive:
        for member in archive:
            parts = Path(member.name).parts
            if (
                len(parts) != 4
                or not member.isfile()
                or not member.name.endswith(".JPEG")
                or parts[3].startswith(".")
            ):
                continue
            assert parts[0] == "imagenette2-160" and parts[1] in splits and parts[2] in NAMES
            assert 0 < member.size < 10_000_000
            handle = archive.extractfile(member)
            assert handle is not None
            splits[parts[1]].append((member.name, handle.read()))
    assert [len(x) for x in splits.values()] == [9469, 3925]
    assert len({name for split in splits.values() for name, _ in split}) == 13394
    return splits


def prepare(folder: Path, samples: list[tuple[str, bytes]], train: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "manifest.json").exists():
        assert json.loads((folder / "manifest.json").read_text())["sha256"] == DIGEST
        return
    if not train:
        (folder / "ground_truth").mkdir(exist_ok=True)
    views = 4 if train else 1
    samples = sorted(samples)
    pixels = np.lib.format.open_memmap(
        folder / "rgb.npy", "w+", np.uint8, (views, len(samples), SIDE, SIDE, 3)
    )
    labels = np.array(
        [list(NAMES).index(name.split("/")[2]) for name, _ in samples], dtype=np.int64
    )

    def write(index: int) -> str:
        name, encoded = samples[index]
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        center = crop_maximal_rectangle(image, SIDE, SIDE)
        pixels[0, index] = cv2_to_np(center)
        if train:
            random = np.random.default_rng([9, index])
            height, width = image.shape[:2]
            side = int(min(height, width) * random.uniform(0.8, 1))
            top = random.integers(height - side + 1)
            left = random.integers(width - side + 1)
            extra = crop_maximal_rectangle(image[top : top + side, left : left + side], SIDE, SIDE)
            pixels[1, index] = pixels[0, index, :, ::-1]
            pixels[2, index] = cv2_to_np(extra)
            pixels[3, index] = pixels[2, index, :, ::-1]
        else:
            assert cv2.imwrite(str(folder / "ground_truth" / f"{index:05}.png"), center)
        return hashlib.sha256(pixels[0, index].tobytes()).hexdigest()

    with ThreadPoolExecutor(12) as workers:
        hashes = list(workers.map(write, range(len(samples))))
    pixels.flush()
    np.save(folder / "labels.npy", labels)
    manifest = dict(
        sha256=DIGEST,
        url=URL,
        names=[name for name, _ in samples],
        classes=list(NAMES.values()),
        views=views,
        center_sha256=hashes,
        counts=np.bincount(labels).tolist(),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(folder, pixels.shape, manifest["counts"], flush=True)


def main() -> None:
    cv2.setNumThreads(1)
    splits = records()
    prepare(TRAIN, splits["train"], True)
    prepare(VAL, splits["val"], False)
    hashes = [
        set(json.loads((folder / "manifest.json").read_text())["center_sha256"])
        for folder in (TRAIN, VAL)
    ]
    print("Shared center crops", len(hashes[0] & hashes[1]))


if __name__ == "__main__":
    main()
