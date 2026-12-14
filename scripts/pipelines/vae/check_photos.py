"""Audit the AR9 distillation photos against the current Axis split before caching codes."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.vae.model import verify_file
from stdev.pipelines.vae.pairs import COUNTS, ORIGINAL_HASH, ORIGINALS, PHOTOS, SCREENED
from stdev.pipelines.vae.producer import EXCLUDED_4KLSDB, reference, thumbnail
from stdev.pipelines.vae.selection import write_json


def sample(name: str) -> tuple[np.ndarray, str]:
    """Return a normalized 32² luminance thumbnail and SHA-256 of decoded 1024² RGB."""
    pixels = cv2.imread(str(PHOTOS / name), cv2.IMREAD_COLOR)
    if pixels is None or pixels.shape != (1024, 1024, 3):
        raise ValueError(f"Bad photo {name}")
    pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
    return thumbnail(pixels).reshape(-1), hashlib.sha256(pixels).hexdigest()


def main() -> None:
    cv2.setNumThreads(1)
    verify_file(ORIGINALS, ORIGINAL_HASH)
    original = json.loads(ORIGINALS.read_text())
    for index in EXCLUDED_4KLSDB:
        shard, row = divmod(index, 629)
        if original[index] != f"{shard:03d}_{row:04d}.png":
            raise ValueError("4KLSDB screening indices moved")
    names = original[: COUNTS["4klsdb"] + 64]
    if min(EXCLUDED_4KLSDB) < len(names):
        raise ValueError("The chosen subset includes known Axis overlaps")
    axis = reference()
    rows = []
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(names), 64):
            batch = names[start : start + 64]
            images, hashes = zip(*pool.map(sample, batch), strict=True)
            scores = np.stack(images) @ axis.T
            rows.extend(
                dict(
                    name=name,
                    sha256=checksum,
                    correlation=float(score.max()),
                    nearest=int(score.argmax() % 1000),
                    mirrored=bool(score.argmax() >= 1000),
                )
                for name, checksum, score in zip(batch, hashes, scores, strict=True)
            )
    overview = dict(
        samples=len(rows),
        unique=len({row["sha256"] for row in rows}),
        max_correlation=max(row["correlation"] for row in rows),
        matches=sum(row["correlation"] > 0.975 for row in rows),
    )
    output = ANALYSIS_OUTPUTS_DIRECTORY / "vae" / "production_v1"
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "distillation_photos.json", dict(summary=overview, photos=rows))
    selected = {}
    for row in rows:
        if row["correlation"] <= 0.975:
            selected.setdefault(row["sha256"], row)
        if len(selected) == COUNTS["4klsdb"]:
            break
    if len(selected) != COUNTS["4klsdb"]:
        raise ValueError("Not enough unique screened photos")
    SCREENED.parent.mkdir(exist_ok=True, parents=True)
    write_json(SCREENED, dict(source_sha256=ORIGINAL_HASH, photos=list(selected.values())))
    print(overview, "accepted", len(selected), "last", row["name"])


if __name__ == "__main__":
    main()
