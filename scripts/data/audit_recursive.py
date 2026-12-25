"""Audit final square targets and disjoint transparent payloads without writing to any training cache."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.vae.producer import thumbnail

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from data_v1 import index, read
from inputs import AXIS, HOLDOUT, MIX, TRAIN


def main() -> None:
    cv2.setNumThreads(1)
    paths = [AXIS, HOLDOUT]
    refs = [read(p / "rgb.npy") for p in paths]
    with ThreadPoolExecutor(8) as pool:
        references = np.stack([thumbnail(x) for group in refs for x in group])
        table = np.concatenate([references, references[:, :, ::-1]]).reshape(4000, -1)
        reserved = {hashlib.sha256(x).hexdigest() for group in refs for x in group}
        keys = {
            row["source_sha256"]
            for row in json.loads((HOLDOUT / "manifest.json").read_text())["entries"]
        }
        alpha = set(json.loads((TRAIN / "rgba.json").read_text()))
        test = BENCHMARK_DATA_DIRECTORY / "prism_recursive_256" / "rgba.json"
        testing = set(json.loads(test.read_text()))
        assert len(alpha) == 2048 and len(testing) == 256 and not (alpha & testing)
        ids = set(alpha)
        retained = {}
        for side in (1024, 768, 512):
            items = index(side)

            def measure(record: list) -> tuple[np.ndarray, bool]:
                name, row, x, y, key = record
                original = read(MIX / name)[row]
                image = np.ascontiguousarray(original[y : y + side, x : x + side])
                return thumbnail(image), hashlib.sha256(image).hexdigest() in reserved

            results = list(pool.map(measure, items))
            if any(found for _, found in results):
                raise ValueError("Exact target match")
            for *_, key in items:
                if key in ids:
                    raise ValueError(key)
                ids.add(key)
            trained = np.stack([a for a, _ in results]).reshape(len(results), -1)
            scores = trained @ table.T
            scores = scores.reshape(len(items), 2, 2, 1000).max(1)
            reports = {}
            for group, path in enumerate(paths):
                matrix = scores[:, group]
                reports[path.name] = dict(
                    maximum=float(matrix.max()),
                    high=[
                        (int(i), int(j), float(matrix[i, j]))
                        for i, j in zip(*np.where(matrix >= 0.95), strict=True)
                    ],
                )
            retained[side] = dict(count=len(items), scores=reports)
        assert not (ids & (testing | keys))
    output = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive/overlap.json"
    output.write_text(json.dumps(retained, indent=2) + "\n")
    print(
        output,
        len(ids),
        [(s, [len(v["high"]) for v in r["scores"].values()]) for s, r in retained.items()],
    )


if __name__ == "__main__":
    main()
