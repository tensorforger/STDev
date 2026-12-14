"""On-disk layout for full-context frozen teacher targets and aligned latent crops."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from stdev.paths import PAIR_CACHE_DIRECTORY, SOURCES_DIRECTORY, TRAINING_DATA_DIRECTORY
from stdev.pipelines.vae.batches import MIX, RGB_SOURCES, read_array
from stdev.pipelines.vae.layers import (
    KINDS,
    PROPORTIONS,
    TRAIN,
    TRAIN_MANIFEST,
    TRAIN_PIXELS,
    groups,
)
from stdev.pipelines.vae.model import digest, verify_file
from stdev.training.run_paths import data_run_paths

PHOTOS = SOURCES_DIRECTORY / "4klsdb_1024"
SCREENED = PAIR_CACHE_DIRECTORY / "vae_photos_v1" / "manifest.json"
ORIGINALS = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k" / "manifest.json"
ORIGINAL_HASH = "35641e402f73d5161a09999dd32a57e38b0f4fd3f20422a5a7c9f020b4bd6030"
COUNTS = dict(zip(RGB_SOURCES, (8192, 4928, 3264), strict=True))
ROWS = {**{name: 32 for name in RGB_SOURCES}, "layers": 128}
SIZES = dict(zip((*RGB_SOURCES, "layers"), (1024, 640, 640, 256), strict=True))
SOURCES = ("opaque", "layers", "independent")
VERSION = 1


def online_files(
    data_run: str, counts: dict[str, int]
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Choose whole cache shards with unique RGB bytes, preserving the original sampling order."""
    data = data_run_paths(data_run)
    identities: set[bytes] = set()
    files, checksums = {}, {}
    for name in ("relaion", "danbooru"):
        available = sorted((data.cache / name).glob("*.npy"))
        requested = counts[name] // ROWS[name]
        if len(available) < requested or counts[name] % ROWS[name]:
            raise ValueError(f"{name} needs {requested} completed shards, found {len(available)}")
        generator = random.Random(70013)
        first = generator.sample(available, requested)
        reserve = sorted(set(available) - set(first))
        generator.shuffle(reserve)
        chosen, hashes = [], []
        skipped = 0
        for path in first + reserve:
            pixels = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                pixels.shape != (ROWS[name], SIZES[name], SIZES[name], 3)
                or pixels.dtype != np.uint8
            ):
                raise ValueError(f"Bad cache shard {path}")
            keys = {hashlib.sha256(image).digest() for image in pixels}
            if len(keys) != ROWS[name] or keys.intersection(identities):
                skipped += 1
                continue
            identities.update(keys)
            chosen.append(path.name)
            hashes.append(hashlib.sha256(pixels).hexdigest())
            if len(chosen) == requested:
                break
        if len(chosen) != requested:
            raise ValueError(f"Insufficient unique images in {name}")
        files[name], checksums[name] = chosen, hashes
        print("Unique images", name, counts[name], "skipped shards", skipped, flush=True)
    return files, checksums


def create_plan(data_run: str, rgb: dict, alpha: dict, smoke: bool) -> dict:
    """Freeze the image identities and parent hashes before any worker starts encoding."""
    if alpha["model_config"]["rgb_sha256"] != rgb["sha256"]:
        raise ValueError("Incompatible RGB and opacity parents")
    verify_file(ORIGINALS, ORIGINAL_HASH)
    verify_file(TRAIN / "manifest.json", TRAIN_MANIFEST)
    counts = {name: 32 if smoke else total for name, total in COUNTS.items()}
    selected = json.loads(SCREENED.read_text())["photos"][: counts["4klsdb"]]
    allowed = set(json.loads(ORIGINALS.read_text())[: COUNTS["4klsdb"] + 64])
    files = {"4klsdb": [row["name"] for row in selected]}
    if len({row["sha256"] for row in selected}) != counts["4klsdb"] or any(
        row["name"] not in allowed or row["correlation"] > 0.975 for row in selected
    ):
        raise ValueError("Invalid 4KLSDB selections")
    if not all((PHOTOS / name).is_file() for name in files["4klsdb"]):
        raise FileNotFoundError(f"Restore the first {counts['4klsdb']} 1024² images under {PHOTOS}")
    online, hashes = online_files(data_run, counts)
    files.update(online)
    subjects = sorted(int(index) for group in groups() for index in (group[:8] if smoke else group))
    counts["layers"] = len(subjects) * 4
    return dict(
        version=VERSION,
        smoke=smoke,
        rgb_run=rgb["run"],
        alpha_run=alpha["run"],
        rgb_sha256=rgb["sha256"],
        alpha_sha256=alpha["sha256"],
        data_run=data_run,
        counts=counts,
        files=files,
        online_sha256=hashes,
        photo_sha256=[row["sha256"] for row in selected],
        subjects=subjects,
        manifest=TRAIN_MANIFEST,
        pixels=TRAIN_PIXELS,
        original_manifest=ORIGINAL_HASH,
    )


def work(plan: dict) -> list[tuple[str, int, int]]:
    return [
        (name, start // ROWS[name], min(ROWS[name], count - start))
        for name, count in plan["counts"].items()
        for start in range(0, count, ROWS[name])
    ]


def record_path(root: Path, source: str, index: int) -> Path:
    return root / source / f"{index:05d}"


def validate(root: Path, plan: dict, hashes: bool) -> dict:
    """Ensure every planned chunk is committed and optionally read back every digest."""
    total = Counter()
    identity = digest(root / "plan.json")
    if json.loads((root / "plan.json").read_text()) != plan:
        raise ValueError("Frozen plan differs from the cache manifest")
    entries = work(plan) + [(f"opaque_{side}", 0, 1) for side in (640, 1024)]
    for name, index, count in entries:
        path = record_path(root, name, index)
        record = json.loads((path / "record.json").read_text())
        expected = {"codes", "gray"} if name.startswith("opaque") else {"codes", "rgb"}
        if name == "layers":
            expected.add("gray")
        if record["plan_sha256"] != identity or set(record["hashes"]) != expected:
            raise ValueError(f"Stale or incomplete fields in {path}")
        if name in plan.get("online_sha256", {}):
            if record["input_sha256"] != plan["online_sha256"][name][index]:
                raise ValueError(f"Different online source at {path}")
        if (record["source"], record["index"], record["count"]) != (name, index, count):
            raise ValueError(f"Wrong shard in {path}")
        for key, checksum in record["hashes"].items():
            file = path / f"{key}.npy"
            if file.stat().st_size != record["sizes"][key]:
                raise ValueError(f"Truncated file {file}")
            if hashes:
                verify_file(file, checksum)
        total[name] += count
    if {name: total[name] for name in plan["counts"]} != plan["counts"]:
        raise ValueError("Incomplete distillation pairs")
    return dict(total)


class TeacherBatches(Dataset):
    """Sample opaque photos, intact layers and independently paired color and opacity."""

    def __init__(self, pair_run: str, process: int, batch: int) -> None:
        self.process, self.batch = process, batch
        self.root = PAIR_CACHE_DIRECTORY / pair_run
        self.plan = json.loads((self.root / "manifest.json").read_text())
        if self.plan["version"] != VERSION:
            raise ValueError("Different pair cache version")
        assets = json.loads((TRAIN / "manifest.json").read_text())["assets"]
        labels = np.array([assets[subject]["kind"] for subject in self.plan["subjects"]])
        self.groups = [np.flatnonzero(labels == kind) for kind in KINDS]
        if min(map(len, self.groups)) < 1:
            raise ValueError("Missing opacity category")

    def layer(self, generator: random.Random) -> tuple[Path, int]:
        category = generator.choices(range(len(KINDS)), PROPORTIONS)[0]
        subject = int(generator.choice(self.groups[category]))
        index, row = divmod(4 * subject + generator.randrange(4), ROWS["layers"])
        return record_path(self.root, "layers", index), row

    def __getitem__(
        self, step: int
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bucket, RGB [B,256,256,3] uint8, gray [B,256,256,1] and [B,32,32,48] FP16, [3] counts."""
        generator = random.Random((step << 16) + self.process + 3347)
        colors = np.empty((self.batch, 256, 256, 3), dtype=np.uint8)
        gray = np.empty((self.batch, 256, 256, 1), dtype=np.float16)
        codes = np.empty((self.batch, 32, 32, 48), dtype=np.float16)
        counts = [0, 0, 0]
        for position in range(self.batch):
            draw = (position + self.process + step) % 4
            if draw == 2:
                path, row = self.layer(generator)
                colors[position] = read_array(path / "rgb.npy")[row]
                codes[position] = read_array(path / "codes.npy")[row]
                gray[position] = read_array(path / "gray.npy")[row]
                counts[1] += 1
                continue
            source = generator.choices(RGB_SOURCES, MIX)[0]
            index, row = divmod(generator.randrange(self.plan["counts"][source]), ROWS[source])
            path = record_path(self.root, source, index)
            side = SIZES[source]
            extent = (side - 256) // 64 + 1
            top, left = 64 * generator.randrange(extent), 64 * generator.randrange(extent)
            y, x = top // 8, left // 8
            colors[position] = read_array(path / "rgb.npy")[row, top : top + 256, left : left + 256]
            codes[position, :, :, :32] = read_array(path / "codes.npy")[row, y : y + 32, x : x + 32]
            if draw < 2:
                path = record_path(self.root, f"opaque_{side}", 0)
                gray[position] = read_array(path / "gray.npy")[
                    0, top : top + 256, left : left + 256
                ]
                codes[position, :, :, 32:] = read_array(path / "codes.npy")[
                    0, y : y + 32, x : x + 32
                ]
                counts[0] += 1
            else:
                path, row = self.layer(generator)
                gray[position] = read_array(path / "gray.npy")[row]
                codes[position, :, :, 32:] = read_array(path / "codes.npy")[row, :, :, 32:]
                counts[2] += 1
        return (
            0,
            torch.from_numpy(colors),
            torch.from_numpy(gray),
            torch.from_numpy(codes),
            torch.tensor(counts),
        )
