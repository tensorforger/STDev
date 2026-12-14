"""Pack completed 4KLSDB sources for random crop access or build the standard FLUX.2 Axis set."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from stdev.paths import REPOSITORY_ROOT, SOURCES_DIRECTORY, TRAINING_DATA_DIRECTORY

SOURCE = SOURCES_DIRECTORY / "4klsdb_1024"
DESTINATION = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
SHARDS = 79


def pack_shard(index: int, workers: ThreadPoolExecutor) -> list[str]:
    """Pack one downloaded shard in source order."""
    prefix = f"{index:03d}"
    if not (SOURCE / f".file_{prefix}.done").exists():
        raise FileNotFoundError(f"Incomplete 4KLSDB shard {prefix}")
    paths = sorted(SOURCE.glob(f"{prefix}_????.png"))
    assert paths
    target = DESTINATION / f"{prefix}.npy"
    if not target.exists():
        temporary = target.with_suffix(".tmp")
        array = np.lib.format.open_memmap(temporary, "w+", np.uint8, (len(paths), 1024, 1024, 3))

        def write_image(item: tuple[int, Path]) -> None:
            row, path = item
            image = cv2.imread(str(path))
            assert image.shape == (1024, 1024, 3)
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=array[row])

        list(workers.map(write_image, enumerate(paths)))
        array.flush()
        temporary.replace(target)
    assert np.load(target, mmap_mode="r").shape == (len(paths), 1024, 1024, 3)
    return [path.name for path in paths]


def build_axis() -> None:
    """Reuse the canonical image preparation and latent export."""
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
    import encode_flux2_datasets as flux

    assert len(flux.list_source_images(flux.AXIS_SOURCE_DIRECTORY)) == 1000
    vae = flux.Flux2VAE(str(flux.VAE_PATH), dtype=flux.VAE_DTYPE)
    flux.build_benchmark(vae, flux.BENCHMARK_DIRECTORY, None, image_workers=24)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis", action="store_true")
    parser.add_argument("--ready-only", action="store_true")
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    if arguments.axis:
        build_axis()
        return
    DESTINATION.mkdir(parents=True, exist_ok=True)
    names = []
    with ThreadPoolExecutor(20) as workers:
        for index in tqdm(range(SHARDS)):
            if arguments.ready_only and not (SOURCE / f".file_{index:03d}.done").exists():
                continue
            names.extend(pack_shard(index, workers))
    print(len(names))
    if not arguments.ready_only:
        assert len(names) <= 50000
        (DESTINATION / "manifest.json").write_text(json.dumps(names, indent=2))


if __name__ == "__main__":
    main()
