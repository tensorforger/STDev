"""Audit small, pinned public samples for native opacity and foreground provenance."""

import hashlib
import io
import json
from collections import Counter, defaultdict

import cv2
import numpy as np
import pyarrow.parquet as parquet
import requests
from huggingface_hub import HfFileSystem
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

SOURCES = {
    "cyberagent/crello": (
        "7997e2f434ee4aa73cf4cdf22c5954cb175872e1",
        "train-00000-of-00031.parquet",
    ),
    "nobg/am2k-rgba": ("ffffc53e399b42cd84e6d0998254c976d050f8ee", "train-00000-of-00018.parquet"),
}
DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "sources"
TYPES = {0: "svg", 1: "text", 2: "image", 3: "background", 4: "svg_mask"}


def read_sample(name: str, columns: list[str]) -> list[dict]:
    """Only request the indicated columns from row group zero of the first training shard."""
    revision, filename = SOURCES[name]
    path = f"datasets/{name}@{revision}/data/{filename}"
    with HfFileSystem(token=False).open(path, block_size=1 << 20) as stream:
        file = parquet.ParquetFile(stream)
        return file.read_row_group(0, columns=columns, use_threads=False).to_pylist()


def pixels(item: dict, mode: str) -> np.ndarray:
    """Decode a stored raster to [H,W,C] RGB or RGBA, or [H,W] alpha, uint8 in [0,255]."""
    with Image.open(io.BytesIO(item["bytes"])) as image:
        return np.asarray(image.convert(mode))


def interior_summary(matte: np.ndarray) -> dict:
    """Describe broad changes in native [H, W] uint8 alpha, excluding four edge pixels."""
    inside = cv2.erode(
        (matte > 0).astype(np.uint8),
        np.ones((9, 9), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    values = matte[inside > 0]
    histogram = np.bincount(values, minlength=256)
    ranks = np.maximum(0, (np.array([5, 50, 95]) * len(values) + 99) // 100 - 1)
    levels = np.searchsorted(histogram.cumsum(), ranks + 1).tolist() if len(values) else []
    count = int(histogram[26:230].sum())
    return dict(
        interior_pixels=len(values),
        mid_interior_pixels=count,
        interior_p05_p50_p95=levels,
        variable_interior=bool(
            len(values) >= 1024 and 10 * count >= len(values) and levels[2] - levels[0] >= 32
        ),
    )


def tally(stats: Counter, matte: np.ndarray) -> None:
    """Count properties of an unmodified [H,W] uint8 alpha plane in [0,255]."""
    detail = interior_summary(matte)
    partial = (matte > 0) & (matte < 255)
    mid = (matte >= 26) & (matte <= 229)
    stats.update(
        images=1,
        pixels=matte.size,
        with_zero=int(not matte.min()),
        with_partial=int(partial.any()),
        with_mid=int(mid.any()),
        partly_transparent_pixels=int(partial.sum()),
        mid_pixels=int(mid.sum()),
        with_mid_interior=int(detail["mid_interior_pixels"] > 0),
        with_variable_interior=int(detail["variable_interior"]),
        variable_256=int(detail["variable_interior"] and max(matte.shape) >= 256),
        max_side_ge_256=int(max(matte.shape) >= 256),
    )


def designs() -> dict:
    """Measure stored image alpha separately from the design layer opacity metadata."""
    rows = read_sample("cyberagent/crello", ["type", "image", "opacity"])
    results = defaultdict(Counter)
    for row in rows:
        for kind, item, opacity in zip(row["type"], row["image"], row["opacity"], strict=True):
            group = results[TYPES[kind]]
            group["elements"] += 1
            if not item or not item["bytes"]:
                group["missing"] += 1
                continue
            group["opacity_below_one"] += int(float(opacity) < 1)
            with Image.open(io.BytesIO(item["bytes"])) as im:
                group["stored_" + im.mode] += 1
                group["format_" + str(im.format)] += 1
                matte = np.asarray(im.convert("RGBA"))[..., 3]
                tally(group, matte)
    return dict(designs=len(rows), groups=dict(results))


def animals() -> dict:
    """Test whether RGB pixels in the cutout differ from the original photograph."""
    rows = read_sample("nobg/am2k-rgba", ["id", "image", "rgba", "mask"])
    stats = Counter()
    for row in rows:
        image = pixels(row["image"], "RGB")
        supplied = pixels(row["rgba"], "RGBA")
        matte = pixels(row["mask"], "L")
        assert image.shape[:2] == supplied.shape[:2] == matte.shape
        tally(stats, matte)
        stats["alpha_matches_mask"] += int(np.array_equal(supplied[..., 3], matte))
        stats["rgb_matches_photo"] += int(np.array_equal(supplied[..., :3], image))
    return dict(photos=len(rows), results=stats)


def authored_layers() -> list[dict]:
    """Verify three native artwork layers as potential controls for interior opacity."""
    assets = (
        (
            "transparent-bubble-soap-bubble",
            "BubbleSimple_1.png",
            "bd7c65edd657e2ff0b477f6016d3bd115330976afa216cafcd22109a3d4b54bc",
        ),
        (
            "bubble",
            "bubble_transparent.png",
            "e5595eea2a574bc94749b7e835d77d9d736a4ea158cb6bce8ca2f4bb9a0a31f1",
        ),
        (
            "bubble-0",
            "bubble_5.png",
            "8edd1b4857fd46f03c0221077e88988d15a3628d0a4e1c97f38a925af96eae37",
        ),
    )
    records = []
    for slug, file, expected in assets:
        url = "https://opengameart.org/sites/default/files/" + file
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest() == expected
        with Image.open(io.BytesIO(response.content)) as raster:
            assert raster.format == "PNG" and raster.mode == "RGBA"
            alpha = np.asarray(raster)[..., 3]
            records.append(
                dict(
                    url=url,
                    source="https://opengameart.org/content/" + slug,
                    sha256=expected,
                    size=list(raster.size),
                    **interior_summary(alpha),
                )
            )
    return records


def main() -> None:
    cv2.setNumThreads(1)
    DESTINATION.mkdir(exist_ok=True, parents=True)
    for name, run in zip(SOURCES, (designs, animals), strict=True):
        revision, filename = SOURCES[name]
        entry = dict(id=name, revision=revision, file=filename, row_group=0, **run())
        print(entry, flush=True)
        (DESTINATION / (name.split("/")[-1] + ".json")).write_text(
            json.dumps(entry, indent=2, sort_keys=True) + "\n"
        )

    controls = authored_layers()
    (DESTINATION / "artwork.json").write_text(json.dumps(controls, indent=2, sort_keys=True) + "\n")
    print(controls, flush=True)


if __name__ == "__main__":
    main()
