"""Fetch the pinned RGBA layer and animal matte shards with SHA-256 verification."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from stdev.paths import SOURCES_DIRECTORY

ROOT = SOURCES_DIRECTORY / "ar10_rgba"
SOURCES = {
    "cyberagent/crello": "7997e2f434ee4aa73cf4cdf22c5954cb175872e1",
    "nobg/AIM-500": "d448a90ad3769eae2264086724cf7c8d03404a3b",
    "nobg/am2k-rgba": "ffffc53e399b42cd84e6d0998254c976d050f8ee",
}


CONTROLS = {
    "kenney_particlePack.zip": "163b839ba7f62f8a420da93a62beaa80013588d5d6b1eb30841e1a553635ad70",
    "smokeParticleAssets.zip": "da9260580d0f6a522496d03783fc9f740f13faa70844b52fb8df90ea9b72cb7a",
    "BubbleSimple_1.png": "bd7c65edd657e2ff0b477f6016d3bd115330976afa216cafcd22109a3d4b54bc",
    "bubble_transparent.png": "e5595eea2a574bc94749b7e835d77d9d736a4ea158cb6bce8ca2f4bb9a0a31f1",
}


def download_control(name: str) -> None:
    """Download only pinned art assets from the original publishers."""
    path = ROOT / name
    if not path.exists():
        response = requests.get("https://opengameart.org/sites/default/files/" + name, timeout=120)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest() == CONTROLS[name]
        path.write_bytes(response.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CONTROLS[name]


def manifest() -> list[dict]:
    entries = []
    for repo, revision in SOURCES.items():
        listing = requests.get(
            f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/data", timeout=30
        )
        listing.raise_for_status()
        for item in listing.json():
            name = Path(item["path"])
            if (
                name.parent != Path("data")
                or name.suffix != ".parquet"
                or not name.name.startswith(("train-", "test-", "validation-"))
            ):
                continue
            entries.append(
                dict(
                    repo=repo,
                    revision=revision,
                    file=name.name,
                    sha256=item["lfs"]["oid"],
                    size=item["size"],
                )
            )
    return entries


def download(row: dict) -> None:
    name = row["file"]
    destination = ROOT / row["repo"].split("/")[-1] / name
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists() and destination.stat().st_size == row["size"]:
        with destination.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]:
                return
    temp = destination.with_suffix(".part")
    for attempt in range(6):
        try:
            url = f"https://huggingface.co/datasets/{row['repo']}/resolve/{row['revision']}/data/{name}?download=1"
            with requests.get(url, timeout=(20, 120), stream=True) as response:
                response.raise_for_status()
                digest = hashlib.sha256()
                with temp.open("wb") as stream:
                    for part in response.iter_content(chunk_size=2**20):
                        digest.update(part)
                        stream.write(part)
            if temp.stat().st_size != row["size"] or digest.hexdigest() != row["sha256"]:
                raise ValueError(f"{name} source digest mismatch")
            temp.replace(destination)
            print("verified", destination.relative_to(ROOT), row["size"], flush=True)
            return
        except (requests.RequestException, ValueError) as error:
            print("retry", name, type(error).__name__, attempt, flush=True)
            if attempt == 5:
                raise RuntimeError(f"Failed to download {name}") from None
            time.sleep(2**attempt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    options = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    entries = manifest()
    (ROOT / "manifest.json").write_text(json.dumps(entries, indent=2))
    print("files", len(entries), "GB", sum(row["size"] for row in entries) / 1e9, flush=True)
    with ThreadPoolExecutor(options.workers) as pool:
        list(pool.map(download_control, CONTROLS))
        list(
            pool.map(
                download, sorted(entries, key=lambda row: (row["file"].split("-")[1], row["repo"]))
            )
        )


if __name__ == "__main__":
    main()
