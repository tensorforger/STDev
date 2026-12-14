"""Index native Crello foreground layers and real AM-2k and AIM-500 mattes before splitting."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pyarrow.parquet as parquet

from stdev.paths import REPOSITORY_ROOT, SOURCES_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/rgba"))
from inspect_sources import interior_summary

ROOT = SOURCES_DIRECTORY / "ar10_rgba"
INDEX = ROOT / "index"


def decode(data: bytes, mode: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    """Return original uint8 [H,W,(C)] bytes, BGR convention."""
    raster = cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    if raster is None or raster.dtype != np.uint8:
        raise ValueError("Invalid 8-bit raster")
    return raster


def matte_info(alpha: np.ndarray) -> dict:
    """Describe the shape of the [H,W] alpha channel, bytes in [0,255]."""
    x, y, width, height = cv2.boundingRect(alpha)
    cropped = alpha[y : y + height, x : x + width]
    signature = cv2.resize(cropped, (32, 32), interpolation=cv2.INTER_AREA)
    fingerprint = cv2.dct(signature.astype(np.float32))[:8, :8].copy()
    fingerprint[0, 0] = 0
    return dict(
        shape=list(alpha.shape),
        bbox=[x, y, width, height],
        alpha_sha=hashlib.sha256(cropped.tobytes()).hexdigest(),
        hash=np.packbits(fingerprint > np.median(fingerprint)).tobytes().hex(),
        thumbnail=signature.tobytes().hex(),
        coverage=float(alpha.mean() / 255),
        partial=int(((alpha > 0) & (alpha < 255)).sum()),
        peak=int(alpha.max()),
        **interior_summary(alpha),
    )


def index_file(entry: dict) -> Counter:
    cv2.setNumThreads(1)
    source = entry["repo"].split("/")[-1]
    path = ROOT / source / entry["file"]
    tag = f"{source}-{path.stem}"
    folder = INDEX / tag
    folder.mkdir(exist_ok=True, parents=True)
    metadata = folder / "index.jsonl"
    if metadata.exists():
        return Counter(json.loads(line)["kind"] for line in metadata.read_text().splitlines())
    data = parquet.ParquetFile(path)
    counts = Counter()
    columns = {
        "crello": ["id", "cluster_index", "type", "image", "opacity"],
        "AIM-500": ["image_name", "image", "mask", "category", "type"],
        "am2k-rgba": ["id", "image", "mask"],
    }[source]
    design = source == "crello"
    index = 0
    temporary = folder / "index.tmp"
    with temporary.open("w") as stream:
        for batch in data.iter_batches(batch_size=8, columns=columns, use_threads=False):
            for row in batch.to_pylist():
                if design:
                    layers = zip(row["image"], row["type"], row["opacity"], strict=True)
                else:
                    layers = [(row["image"], None, 1.0)]
                for offset, (item, kind, opacity) in enumerate(layers):
                    if item is None or not item["bytes"]:
                        continue
                    stored = item["bytes"]
                    if design:
                        if kind not in (0, 1, 2) or not stored.startswith(b"\x89PNG"):
                            continue
                        pixel = decode(stored)
                        if pixel.ndim != 3 or pixel.shape[2] != 4 or max(pixel.shape[:2]) < 128:
                            continue
                        alpha = pixel[:, :, 3].copy()
                        if alpha.min() > 0 or alpha.max() < 48 or cv2.countNonZero(alpha) < 512:
                            continue
                        x, y, w, h = cv2.boundingRect(alpha)
                        if min(w, h) < 10 or max(w, h) < 110:
                            continue
                        kind_name = ("art", "text", "cutout")[kind]
                        cluster = str(row["cluster_index"])
                        template = str(row["id"])
                        mask = None
                    else:
                        mask = row["mask"]["bytes"]
                        alpha = decode(mask, cv2.IMREAD_GRAYSCALE)
                        template = str(row.get("image_name", row.get("id")))
                        cluster = template
                        kind_name = "aim_" + row["category"] if "category" in row else "fur"
                    detail = matte_info(alpha)
                    if design and detail["partial"] < 32:
                        continue
                    name = f"{index:05d}_{offset:04d}"
                    raster = folder / (name + ".bin")
                    raster.write_bytes(stored)
                    if mask is not None:
                        raster.with_suffix(".alpha").write_bytes(mask)
                    record = dict(
                        source=source,
                        shard=tag,
                        split=path.name.split("-")[0],
                        template=template,
                        cluster=cluster,
                        offset=offset,
                        kind=kind_name,
                        opacity=opacity,
                        file=str(raster.relative_to(INDEX)),
                        rgb_sha=hashlib.sha256(stored).hexdigest(),
                        **detail,
                    )
                    counts[kind_name] += 1
                    stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                index += 1
    assert index == data.metadata.num_rows
    temporary.replace(metadata)
    print(tag, index, dict(counts), flush=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    entries = json.loads((ROOT / "manifest.json").read_text())
    assert len(entries) == 57
    with ProcessPoolExecutor(args.workers) as pool:
        counts = sum(pool.map(index_file, entries), Counter())
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
