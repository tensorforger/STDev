"""Prepare, screen, encode and verify Taiga's fixed multi-source, multi-resolution pool."""

import argparse
import fcntl
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from stdev.paths import BENCHMARK_DATA_DIRECTORY, SOURCES_DIRECTORY, TRAINING_DATA_DIRECTORY
from stdev.pipelines.h3_translator.pretrain.corruption import large_crop_region
from stdev.pipelines.vae.producer import thumbnail

RAW = SOURCES_DIRECTORY / "ayvae_scaling"
MIX = TRAINING_DATA_DIRECTORY / "taiga_mix"
AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_taiga"
SOURCES = ("4klsdb", "relaion", "danbooru", "prism")
SHAPES = ((512, 512), (512, 768), (768, 768), (768, 1024), (1024, 1024), (1024, 1536))
LIMIT = 0.95


def as_rgb(path: Path) -> tuple[str, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return the exact training target plus two centered leakage signatures, before and after cropping."""
    prism = path.parent.parent.name == "prism"
    generator = random.Random(path.stem)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != path.stem:
        raise ValueError(f"Changed payload {path}")
    try:
        original = cv2.imdecode(
            np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED if prism else cv2.IMREAD_COLOR
        )
        if original is None or original.dtype != np.uint8:
            return None
        height, width = original.shape[:2]
        if min(height, width) < (300 if prism else 512) or height * width > 48000000:
            return None
        if prism:
            if original.ndim != 3 or original.shape[-1] != 4:
                return None
            alpha = original[..., 3:4].astype(np.float32) / 255
            if alpha.mean() < 0.025 or alpha.min() == 1:
                return None
            color = generator.choices([0, 255, None], [1, 2, 3])[0]
            background = (
                color
                if color is not None
                else np.asarray([generator.randrange(256) for _ in range(3)], np.float32)
            )
            original = np.rint(original[..., :3] * alpha + (1 - alpha) * background).astype(
                np.uint8
            )
        image = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        prior = thumbnail(image)
        if min(width, height) < 512:
            factor = 512 / min(width, height)
            width, height = round(factor * width), round(factor * height)
            if width * height > 48000000:
                return None
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
        candidates = [(h, w) if height <= width else (w, h) for h, w in SHAPES]
        candidates = [(h, w) for h, w in candidates if h <= height and w <= width]
        weights = [(h * w) ** 0.9 for h, w in candidates]
        target_height, target_width = generator.choices(candidates, weights=weights)[0]
        region = large_crop_region(image, target_width, target_height, generator)
        target = cv2.resize(region, (target_width, target_height), interpolation=cv2.INTER_AREA)
        if target.std() < 1.0 or (prism and np.max(target.std((0, 1))) < 3):
            return None
        return path.stem, target, prior, thumbnail(target)
    except cv2.error:
        return None


def publish(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def save_group(directory: Path, items: list[tuple[str, np.ndarray]], number: int) -> None:
    """Store one homogeneous byte RGB array and the list of original payload digests."""
    height, width = items[0][1].shape[:2]
    root = directory / f"rgb_{height}x{width}_{number:04d}"
    target = root.with_suffix(".npy")
    identifiers = [key for key, _ in items]
    temporary = target.with_suffix(".partial")
    if target.exists():
        if json.loads(root.with_suffix(".json").read_text()) != identifiers:
            raise RuntimeError(f"Different digest order in {target}")
        return
    array = np.lib.format.open_memmap(temporary, "w+", np.uint8, (len(items), height, width, 3))
    for i, (_, pixels) in enumerate(items):
        array[i] = pixels
    array.flush()
    publish(root.with_suffix(".json"), identifiers)
    temporary.replace(target)


def prepare(name: str, count: int) -> None:
    """Freeze the source list, check Axis leakage in both orientations and group by geometry."""
    directory = MIX / name
    directory.mkdir(exist_ok=True, parents=True)
    folder = RAW / name / "images"
    manifest = directory / "inputs.json"
    if manifest.exists():
        paths = [folder / filename for filename in json.loads(manifest.read_text())]
    else:
        paths = sorted(folder.glob("*.bin"))
        if not paths or len(paths) < count:
            raise ValueError(f"Only {len(paths)} {name} payloads available")
        paths = paths[:count] if count else paths
        publish(manifest, [p.name for p in paths])
    truth = np.load(AXIS / "rgb.npy", mmap_mode="r")
    if len(truth) != 1000:
        raise ValueError("Incomplete Axis reference")
    reference_hashes = {hashlib.sha256(image).hexdigest() for image in truth}
    with ThreadPoolExecutor(10) as workers:
        references = np.stack(list(workers.map(thumbnail, truth)))
        features = np.concatenate([references, references[:, :, ::-1]]).reshape(2000, -1)
        groups = defaultdict(list)
        numbers = Counter()
        shapes = Counter()
        maximum = 0
        rejected = []
        hashes = set()
        for start in range(0, len(paths), 48):
            loaded = list(workers.map(as_rgb, paths[start : start + 48]))
            rows = [item for item in loaded if item is not None]
            if not rows:
                continue
            checks = np.stack([item[2:] for item in rows])
            similarity = (checks.reshape(-1, 1024) @ features.T).reshape(len(rows), -1).max(axis=1)
            for (key, pixels, _, _), score in zip(rows, similarity, strict=True):
                digest = hashlib.sha256(pixels).hexdigest()
                if score >= LIMIT or digest in reference_hashes:
                    rejected.append((key, float(score)))
                    continue
                if digest in hashes:
                    continue
                maximum = max(maximum, float(score))
                hashes.add(digest)
                shape = pixels.shape[:2]
                shapes[f"{shape[0]}x{shape[1]}"] += 1
                group = groups[shape]
                group.append((key, pixels))
                if len(group) == 64:
                    save_group(directory, group, numbers[shape])
                    numbers[shape] += 1
                    group.clear()
        for shape, group in groups.items():
            if group:
                save_group(directory, group, numbers[shape])
    report = dict(
        staged=len(paths),
        retained=len(hashes),
        shapes=dict(shapes),
        limit=LIMIT,
        maximum=maximum,
        flagged=rejected,
        input_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    publish(directory / "audit.json", report)
    print(name, report, flush=True)


def batches(names: list[str]) -> list[Path]:
    return [path for name in names for path in sorted((MIX / name).glob("rgb_*.npy"))]


def output(path: Path, encoder: str) -> Path:
    return path.with_name(encoder + path.name.removeprefix("rgb"))


def encode_groups(names: list[str], sources: list[str], seconds: int) -> None:
    """Partition independent encoding jobs with advisory locks across any number of workers."""
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from encode_ar12 import Encoder, encode

    begin = time.monotonic()
    with torch.inference_mode():
        for source in sources:
            encoder = None
            for path in batches(names):
                if seconds and time.monotonic() - begin >= seconds:
                    return
                target = output(path, source)
                if target.exists():
                    continue
                with target.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if target.exists():
                        continue
                    if encoder is None:
                        encoder = Encoder(source)
                    encode(
                        encoder,
                        path,
                        target,
                        len(json.loads(path.with_suffix(".json").read_text())),
                    )
            del encoder


def verify(names: list[str]) -> None:
    """Verify source audits and byte-identical row order of the RGB, H3 and FLUX caches."""
    rows = []
    seen = set()
    for name in names:
        report = json.loads((MIX / name / "audit.json").read_text())
        if report["maximum"] >= LIMIT:
            raise ValueError(report)
        count = 0
        for path in batches([name]):
            rgb = np.load(path, mmap_mode="r")
            digest = hashlib.sha256(rgb).hexdigest()
            length, height, width, channels = rgb.shape
            identifiers = json.loads(path.with_suffix(".json").read_text())
            if len(identifiers) != length or channels != 3 or rgb.dtype != np.uint8:
                raise ValueError(path)
            for source, stride, size in (("h3", 16, 24), ("flux", 8, 32)):
                target = output(path, source)
                record = json.loads(target.with_suffix(".json").read_text())
                codes = np.load(target, mmap_mode="r")
                shape = (length, size, height // stride, width // stride)
                if record["sha256"] != digest or codes.shape != shape or codes.dtype != np.float16:
                    raise ValueError(target)
            selected = [i for i, key in enumerate(identifiers) if key not in seen]
            seen.update(identifiers)
            count += length
            rows.append(
                dict(path=str(path.relative_to(MIX)), height=height, width=width, rows=selected)
            )
        if count != report["retained"]:
            raise ValueError((name, count, report["retained"]))
        print("verified", name, count, flush=True)
    publish(MIX / "index.json", rows)
    print("unique", len(seen))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "encode", "verify"))
    parser.add_argument("--names", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--sources", nargs="+", choices=("flux", "h3"), default=["h3", "flux"])
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--seconds", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.action == "prepare":
        for name in args.names:
            prepare(name, args.count)
    elif args.action == "encode":
        encode_groups(args.names, args.sources, args.seconds)
    elif args.action == "verify":
        verify(args.names)


if __name__ == "__main__":
    main()
