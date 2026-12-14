"""Measure geometric agreement of the strongest image retrievals using local SIFT matches."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from overlap import DATA, OUTPUT, REFERENCE
from retrieval import SIDE


def describe(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[224,224,3] RGB bytes to local positions [N,2] and SIFT vectors [N,128]."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    points, descriptors = cv2.SIFT_create(nfeatures=400, contrastThreshold=0.02).detectAndCompute(
        gray, None
    )
    if descriptors is None:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 128), dtype=np.float32)
    return np.array([point.pt for point in points], dtype=np.float32), descriptors


def score(
    query: tuple[np.ndarray, np.ndarray],
    candidate: tuple[np.ndarray, np.ndarray],
    a: np.ndarray,
    b: np.ndarray,
) -> dict:
    """Compare two sets of SIFT descriptors and the corresponding [224,224,3] thumbnails."""
    locations, first = query
    positions, second = candidate
    empty = dict(matches=0, inliers=0, coverage=0, overlap=0, error=None)
    if min(len(first), len(second)) < 3:
        return empty
    matches = cv2.BFMatcher().knnMatch(first, second, k=2)
    accepted = {}
    for best, alternative in sorted(matches, key=lambda pair: pair[0].distance):
        if best.distance < 0.75 * alternative.distance and best.trainIdx not in accepted:
            accepted[best.trainIdx] = best.queryIdx
    if len(accepted) < 4:
        return empty
    x = locations[list(accepted.values())]
    y = positions[list(accepted.keys())]
    matrix, mask = cv2.estimateAffinePartial2D(
        x, y, method=cv2.RANSAC, ransacReprojThreshold=2, maxIters=1000
    )
    if matrix is None:
        return empty
    selected = mask.reshape(-1) > 0
    count = int(selected.sum())
    area = cv2.contourArea(cv2.convexHull(x[selected])) / SIDE**2
    overlap = 0.0
    error = None
    if count >= 5 and area > 0.003:
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        aligned = cv2.warpAffine(b, matrix, (SIDE, SIDE), flags=flags)
        valid = (
            cv2.warpAffine(np.ones((SIDE, SIDE), np.float32), matrix, (SIDE, SIDE), flags=flags)
            > 0.999
        )
        overlap = float(valid.mean())
        if overlap > 0:
            error = float(np.abs(a[valid].astype(np.float32) - aligned[valid]).mean())
    return dict(matches=len(accepted), inliers=count, coverage=area, overlap=overlap, error=error)


def view(records: list[dict], val: np.ndarray, shards: list[np.ndarray], label: str) -> None:
    """Write pairs of [224,224,3] RGB thumbnails ordered by a specified score."""
    images = DEV_DIRECTORY / "ar09_vae" / "images"
    images.mkdir(exist_ok=True, parents=True)
    for start in range(0, len(records), 20):
        selected = records[start : start + 20]
        canvas = Image.new("RGB", (1620, 96 + 228 * ((len(selected) + 3) // 4)), "#F5F8FB")
        pen = ImageDraw.Draw(canvas)
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
        pen.text((20, 16), f"Potential shared photos    /    {label}", font=bold, fill="#182F49")
        pen.text(
            (20, 53),
            "Axis at left, 4KLSDB at right. Labels give image IDs, DINOv2 similarity and the number of geometrically consistent SIFT matches.",
            font=font,
            fill="#465F78",
        )
        for index, row in enumerate(selected):
            x = 20 + 396 * (index % 4)
            y = 86 + 228 * (index // 4)
            shard, offset = divmod(row["index"], 629)
            origin = shards[shard][offset]
            pair = [val[row["axis"]], origin[:, ::-1] if row["flip"] else origin]
            pen.text(
                (x, y),
                f"#{row['axis']:04d}    /    {row['train']}    /    {row['score']:.3f}    /    {row['inliers']}",
                font=font,
                fill="#182F49",
            )
            for column, item in enumerate(pair):
                canvas.paste(
                    Image.fromarray(item).resize((190, 190), Image.Resampling.LANCZOS),
                    (x + 194 * column, y + 22),
                )
        path = images / f"axis-{label}-{start // 20 + 1}.png"
        canvas.save(path)
        print(path)


def main() -> None:
    cv2.setNumThreads(1)
    records = json.loads((OUTPUT / "retrieved.json").read_text())
    val = np.load(OUTPUT / f"rgb_{REFERENCE.stem}.npy", mmap_mode="r")
    shards = [
        np.load(OUTPUT / f"rgb_{path.stem}.npy", mmap_mode="r")
        for path in sorted(DATA.glob("*.npy"))
    ]
    grouped = [[] for _ in val]
    for row in records:
        grouped[row["axis"]].append(row)

    def verify(items: list[dict]) -> list[dict]:
        a = val[items[0]["axis"]]
        query = describe(a)
        reflected = describe(a[:, ::-1])
        result = []
        for row in items:
            shard, offset = divmod(row["index"], 629)
            b = shards[shard][offset]
            candidate = describe(b)
            direct = score(query, candidate, a, b)
            mirror = score(reflected, candidate, a[:, ::-1], b)
            flip = mirror["inliers"] > direct["inliers"]
            result.append(dict(**row, **(mirror if flip else direct), flip=flip))
        return result

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = [item for part in pool.map(verify, grouped) for item in part]
    results.sort(key=lambda r: r["inliers"], reverse=True)
    (OUTPUT / "geometry.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    strong = [
        r
        for r in results
        if r["inliers"] >= 10 or (r["error"] is not None and r["error"] < 12 and r["overlap"] > 0.5)
    ]
    top = sorted(results, key=lambda r: r["score"], reverse=True)[:40]
    print(
        "Geometric candidates",
        len(strong),
        [(r["axis"], r["index"], r["inliers"]) for r in strong[:30]],
    )
    view(strong[:80], val, shards, "geometry")
    view(top, val, shards, "retrieval")


if __name__ == "__main__":
    main()
