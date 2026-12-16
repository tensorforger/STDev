"""Fetch filtered training sources and retain distinct image payloads."""

import hashlib
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from stdev.paths import TRAINING_DATA_DIRECTORY
from stdev.pipelines.ayvae.sources import layers
from stdev.pipelines.vae.producer import images

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import DIRECTORY, download, files


def accept(name: str, item: tuple[int, bytes]) -> tuple[str, bytes] | None:
    data = item[1]
    try:
        with Image.open(io.BytesIO(data)) as image:
            if (
                min(image.size) < (300 if name == "prism" else 512)
                or image.width * image.height > 48000000
            ):
                return None
            if name == "prism" and "A" not in image.getbands():
                return None
    except Exception:
        if data[4:12] != b"ftypavif":
            return None
    return hashlib.sha256(data).hexdigest(), data


def main(name: str, limit: int) -> None:
    folder = DIRECTORY / name / "images"
    folder.mkdir(exist_ok=True, parents=True)
    encoded = TRAINING_DATA_DIRECTORY / "ayvae_scaling" / name
    seen = {p.stem for p in encoded.glob("*.safetensors")} | {p.stem for p in folder.glob("*.bin")}
    count = len(seen)
    start = time.time()
    initial = count
    with ThreadPoolExecutor(3) as worker:
        paths = files(name)[slice(*map(int, sys.argv[3:]))] if len(sys.argv) > 3 else files(name)
        for index, path in enumerate(paths):
            if count >= limit:
                break
            marker = folder / (Path(path).name + ".done")
            if marker.exists():
                continue
            local = download(name, path)
            if index + 1 < len(paths) and name != "relaion":
                worker.submit(download, name, paths[index + 1])
            stream = layers(local) if name == "prism" else images(local, name, 0)
            try:
                for item in stream:
                    result = accept(name, item)
                    if result is None:
                        continue
                    digest, data = result
                    target = folder / (digest + ".bin")
                    if digest in seen or target.exists():
                        continue
                    temporary = target.with_suffix(f".{time.time_ns()}.tmp")
                    temporary.write_bytes(data)
                    temporary.replace(target)
                    seen.add(digest)
                    count += 1
                    if count % 500 == 0:
                        print(
                            name,
                            count,
                            round((count - initial) / (time.time() - start), 2),
                            flush=True,
                        )
                    if count >= limit:
                        break
                else:
                    marker.touch()
                    if name != "relaion":
                        local.unlink()
                    print(name, index, "finished", count, flush=True)
            finally:
                stream.close()
    print(name, count, "complete", flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    limit = int(sys.argv[2])
    main(name, limit)
