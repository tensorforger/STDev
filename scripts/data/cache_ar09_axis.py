"""Lossless packed mirror of the canonical Axis ground truth for repeated roundtrips."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from stdev.paths import BENCHMARK_CACHE_DIRECTORY, BENCHMARK_DATA_DIRECTORY


def main() -> None:
    name = "axis_v1_1k_flux2_2x"
    source = BENCHMARK_DATA_DIRECTORY / name
    names = json.loads((source / "manifest.json").read_text())["sample_names"]
    assert names == [f"{index:04d}" for index in range(1000)]
    destination = BENCHMARK_CACHE_DIRECTORY / name / "rgb.npy"
    destination.parent.mkdir(exist_ok=True, parents=True)
    temporary = destination.with_suffix(".tmp")
    pixels = np.lib.format.open_memmap(temporary, "w+", np.uint8, (len(names), 1024, 1024, 3))

    def convert(index: int) -> None:
        image = cv2.imread(str(source / "ground_truth" / f"{names[index]}.png"))
        pixels[index] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(12) as workers:
        list(workers.map(convert, range(len(names))))
    pixels.flush()
    temporary.replace(destination)


if __name__ == "__main__":
    main()
