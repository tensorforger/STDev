"""Separate templates and subjects, then screen repeated alpha shapes before drawing any views."""

import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from download_ar10 import CONTROLS
from index_ar10 import INDEX, ROOT, decode, matte_info

SEED = 103711
LIMITS = {"text": 8192, "art": 8192, "soft": 1024, "cutout": 2048, "fur": 1800, "effects": 128}
EVALUATION = {"soft": 96, "cutout": 160, "text": 384, "art": 384, "fur": 160}


def effect_layers() -> list[dict]:
    """The two independent bubble controls are evaluation-only."""
    folder = INDEX / "effects"
    folder.mkdir(exist_ok=True)
    records = []
    for archive, digest in CONTROLS.items():
        path = ROOT / archive
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        if archive.endswith(".png"):
            layers = [(archive, path.read_bytes())]
            split = "test"
        else:
            with zipfile.ZipFile(path) as source:
                layers = [
                    (name, source.read(name))
                    for name in sorted(source.namelist())
                    if name.startswith("PNG/") and name.endswith(".png") and "Rotated" not in name
                ]
            split = "train"
        for name, data in layers:
            image = decode(data)
            if image.ndim != 3 or image.shape[-1] != 4 or not np.any(image[:, :, 3]):
                continue
            target = folder / f"{len(records):04d}.bin"
            target.write_bytes(data)
            records.append(
                dict(
                    source="OpenGameArt",
                    shard=archive,
                    split=split,
                    template=name,
                    cluster=archive,
                    offset=0,
                    kind="effects" if split == "train" else "bubbles",
                    opacity=1,
                    file=str(target.relative_to(INDEX)),
                    rgb_sha=hashlib.sha256(data).hexdigest(),
                    **matte_info(image[:, :, 3]),
                )
            )
    return records


def signature(rows: list[dict]) -> np.ndarray:
    """Unit [N,1024] vectors from tight-cropped alpha, for scale and opacity invariant matching."""
    values = np.stack(
        [np.frombuffer(bytes.fromhex(r["thumbnail"]), np.uint8) for r in rows]
    ).astype(np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def reflection(vectors: np.ndarray) -> np.ndarray:
    """Reflect [N,1024] thumbnails horizontally."""
    return vectors.reshape(-1, 32, 32)[:, :, ::-1].reshape(-1, 1024)


def diverse(rows: list[dict], limit: int, templates: set[str]) -> list[dict]:
    """Keep distinct template IDs and avoid multiple crops of the same evaluation shape."""
    vectors = signature(rows)
    flipped = reflection(vectors)
    chosen = []
    keep = []
    hashes = []
    for i, row in enumerate(rows):
        if row["template"] in templates:
            continue
        stamp = int(row["hash"], 16)
        if any((stamp ^ value).bit_count() <= 5 for value in hashes):
            continue
        if keep:
            distances = np.einsum("ij,j->i", vectors[keep], vectors[i])
            if (
                distances.max() >= 0.985
                or np.einsum("ij,j->i", vectors[keep], flipped[i]).max() >= 0.985
            ):
                continue
        keep.append(i)
        hashes.append(stamp)
        templates.add(row["template"])
        chosen.append(row)
        if len(chosen) == limit:
            break
    print(rows[0]["kind"], len(chosen), "of", limit, flush=True)
    return chosen


def training_pool(candidates: list[dict], held: list[dict]) -> tuple[list[dict], dict]:
    """Block source reuse, exact identity and close alpha shapes across splits."""
    forbidden = {r["template"] for r in held}
    reserved = {r["rgb_sha"] for r in held}
    occupied = {r["alpha_sha"] for r in held}
    excluded = Counter()
    pool = []
    for r in candidates:
        if r["template"] in forbidden or r["rgb_sha"] in reserved or r["alpha_sha"] in occupied:
            excluded["exact"] += 1
            continue
        occupied.add(r["alpha_sha"])
        pool.append(r)
    references = signature(held)
    references = np.concatenate((references, reflection(references))).T.copy()
    hashes = np.array([int(r["hash"], 16) for r in held], dtype=np.uint64)
    selected = defaultdict(list)
    for start in range(0, len(pool), 1024):
        rows = pool[start : start + 1024]
        vectors = signature(rows)
        closest = np.max(vectors @ references, axis=1)
        keys = np.array([int(r["hash"], 16) for r in rows], dtype=np.uint64)
        nearest = np.bitwise_count(keys[:, None] ^ hashes).min(1)
        for row, distance, bits in zip(rows, closest, nearest, strict=True):
            if bits <= 5 or distance >= 0.985:
                excluded["near"] += 1
                continue
            group = row["kind"]
            selected[group].append(row)
    sizes = {k: len(rows) for k, rows in selected.items()}
    final = [r for k, limit in LIMITS.items() for r in selected[k][:limit]]
    return final, dict(available=sizes, excluded=dict(excluded))


def main() -> None:
    cv2.setNumThreads(1)
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    training = []
    for path in sorted(INDEX.glob("*/index.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["source"] == "crello":
                    w, h = row["bbox"][-2:]
                    if (
                        max(h, w) < 192
                        or min(h, w) < 24
                        or row["partial"] < 128
                        or row["coverage"] > 0.975
                    ):
                        continue
                    if row["kind"] in ("art", "cutout") and row["variable_interior"]:
                        row["original"] = row["kind"]
                        row["kind"] = "soft"
                    if row["split"] == "train":
                        training.append(row)
                        continue
                groups[row["kind"]].append(row)
    for record in effect_layers():
        if record["split"] == "train":
            training.append(record)
        else:
            groups["bubbles"].append(record)
    held = []
    templates = set()
    for kind, limit in EVALUATION.items():
        rows = groups[kind]
        rng.shuffle(rows)
        chosen = diverse(rows, limit, templates)
        held.extend(chosen)
        if kind == "fur":
            training.extend(row for row in rows if row["template"] not in templates)
    for key in sorted(groups):
        if key.startswith("aim_") or key == "bubbles":
            held.extend(groups[key])
    assert len({r["template"] for r in held}) == len(held)
    rng.shuffle(training)
    chosen, audit = training_pool(training, held)
    assert not {r["cluster"] for r in chosen if r["source"] == "crello"}.intersection(
        {r["cluster"] for r in held if r["source"] == "crello"}
    )
    assert not {r["template"] for r in chosen}.intersection({r["template"] for r in held})
    report = dict(
        seed=SEED,
        train=dict(Counter(r["kind"] for r in chosen)),
        test=dict(Counter(r["kind"] for r in held)),
        **audit,
    )
    print(report, flush=True)
    for path, rows in [("train", chosen), ("test", held)]:
        for record in rows:
            record.pop("thumbnail")
            record["trusted"] = record["source"] in ("crello", "OpenGameArt")
        (ROOT / f"{path}.json").write_text(json.dumps(rows, sort_keys=True))
    (ROOT / "split.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
