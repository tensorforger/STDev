"""Record, back up and recover the selected decoder packages and full-precision weights."""

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    EXPORTS_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)
from stdev.storage.checkpoints import CHECKPOINT_BUCKET, download_checkpoint, upload_checkpoint
from stdev.storage.client import get_s3_client
from stdev.vaes.taiga import EFFORTS, SOURCES, decoder_name, read_metadata

PHASE = "ar12_taiga"
MANIFEST = RESEARCH_DIRECTORY / PHASE / "artifacts.json"
VERIFY = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "verification"


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def local_path(item: dict) -> Path:
    """Restrict restoration to known export names and this phase's decoder checkpoints."""
    source, effort = item["source"], item["effort"]
    name = decoder_name(source, effort)
    if item["prefix"] != f"taiga_{source}_v1_{effort}":
        raise ValueError("Unexpected storage prefix")
    if item["kind"] == "decoder" and item["filename"] == name:
        return EXPORTS_DIRECTORY / name
    run = item["run"]
    filename = item["filename"]
    if len(run) != 8 or not run.startswith("run_") or not run[4:].isdigit():
        raise ValueError("Unexpected research artifact")
    directory = RESEARCH_OUTPUTS_DIRECTORY / PHASE / run
    if item["kind"] == "metadata" and filename in ("plan.json", "training.json"):
        return directory / filename
    if (
        item["kind"] != "research"
        or not filename.endswith(".safetensors")
        or Path(filename).name != filename
    ):
        raise ValueError("Unexpected checkpoint path")
    return directory / "checkpoints" / filename


def validate(path: Path, item: dict) -> None:
    if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
        raise ValueError(f"Checkpoint size or SHA-256 mismatch at {path}")


def describe(source: str, effort: str) -> list[dict]:
    name = decoder_name(source, effort)
    path = EXPORTS_DIRECTORY / name
    meta = read_metadata(path)
    if meta["source"] != source or meta["effort"] != effort:
        raise ValueError(name)
    shared = dict(
        source=source,
        effort=effort,
        prefix=f"taiga_{source}_v1_{effort}",
        run=meta["run"],
        steps=meta["steps"],
    )
    decoder = dict(
        **shared, kind="decoder", filename=name, bytes=path.stat().st_size, sha256=digest(path)
    )
    research = dict(
        **shared,
        kind="research",
        filename=meta["checkpoint"] + ".safetensors",
        sha256=meta["checkpoint_sha256"],
    )
    original = local_path(research)
    research["bytes"] = original.stat().st_size
    validate(original, research)
    records = [decoder, research]
    for filename in ("plan.json", "training.json"):
        record = dict(**shared, kind="metadata", filename=filename)
        location = local_path(record)
        record.update(bytes=location.stat().st_size, sha256=digest(location))
        records.append(record)
    return records


def manifest() -> list[dict]:
    rows = [item for family in SOURCES for effort in EFFORTS for item in describe(family, effort)]
    if MANIFEST.exists() and json.loads(MANIFEST.read_text()) != rows:
        raise FileExistsError("The published selection already has a different artifact manifest")
    temporary = MANIFEST.with_suffix(".pending")
    temporary.write_text(json.dumps(rows, indent=2) + "\n")
    temporary.replace(MANIFEST)
    return rows


def synchronize(item: dict, mode: str) -> str:
    path = local_path(item)
    prefix = item["prefix"]
    key = f"{prefix}/{path.name}"
    if mode == "backup":
        validate(path, item)
        listing = get_s3_client().list_objects_v2(Bucket=CHECKPOINT_BUCKET, Prefix=key)
        if not any(x["Key"] == key for x in listing.get("Contents", [])):
            upload_checkpoint(
                path, prefix, CHECKPOINT_BUCKET, kept_uploads=1_000_000, delete_local=False
            )
    if mode == "restore" and path.exists():
        validate(path, item)
        return f"verified local {key}"
    VERIFY.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=VERIFY) as staging:
        temporary = download_checkpoint(prefix, path.name, Path(staging) / path.name)
        validate(temporary, item)
        if mode == "restore":
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary.replace(path)
    return f"verified remote {key} {item['sha256']}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("manifest", "backup", "restore", "verify"))
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--effort", choices=EFFORTS)
    parser.add_argument(
        "--research", action="store_true", help="Also restore full precision research weights"
    )
    args = parser.parse_args()
    rows = manifest() if args.mode == "manifest" else json.loads(MANIFEST.read_text())
    if args.mode == "manifest":
        print(f"{len(rows)} artifacts at {MANIFEST}")
        return
    selected = [
        r
        for r in rows
        if (args.mode != "restore" or args.research or r["kind"] == "decoder")
        and (not args.source or args.source == r["source"])
        and (not args.effort or args.effort == r["effort"])
    ]
    if not selected:
        raise ValueError("Empty selection")
    with ThreadPoolExecutor(max_workers=3) as workers:
        for message in workers.map(lambda item: synchronize(item, args.mode), selected):
            print(message, flush=True)


if __name__ == "__main__":
    main()
