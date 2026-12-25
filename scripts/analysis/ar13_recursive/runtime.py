"""Install just the pinned Steppe 2.0.0 reference code under the local scratch tree."""

import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

from stdev.paths import DEV_DIRECTORY

COMMIT = "b84be942ad26134ab5bcd61d576b9fa9a305a079"
SOURCE = "https://codeload.github.com/TensorForger/ComfyUI-Steppe/tar.gz/" + COMMIT
DIGEST = "6b5ba45ad93cd2f4a80a4bd55f7d1b9681785c19f6a3b2a150177cbb6c0f4e2f"
FOLDER = DEV_DIRECTORY / "ar13_recursive/comfy"


def prepare() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SOURCE, timeout=90) as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected reference runtime archive")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for entry in archive:
            path = Path(entry.name)
            relative = Path(*path.parts[1:])
            if (
                not entry.isfile()
                or relative.suffix != ".py"
                or relative.parts[0] not in ("steppe", "scripts")
                or ".." in relative.parts
            ):
                continue
            destination = FOLDER / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.extractfile(entry).read())
    print(FOLDER, COMMIT)


if __name__ == "__main__":
    prepare()
