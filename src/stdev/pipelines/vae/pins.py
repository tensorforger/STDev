"""Store the selected inference checkpoint alongside the terminal training checkpoint in R2."""

import hashlib
import json
from contextlib import closing
from pathlib import Path

from stdev.paths import EXPORTS_DIRECTORY
from stdev.pipelines.vae.model import verify_file
from stdev.pipelines.vae.selection import selection, write_json
from stdev.storage.checkpoints import CHECKPOINT_BUCKET, download_checkpoint
from stdev.storage.client import get_s3_client
from stdev.training.run_paths import training_run_paths
from stdev.vaes.steppe_rgba_vae import DECODER_FORMAT, FORMAT, read_metadata


def check_record(run: str, record: dict) -> Path:
    """Check that the R2 record addresses exactly this run's weight file."""
    if Path(run).name != run or not run or record["run"] != run:
        raise ValueError(f"Different run in selected checkpoint {run}")
    label, step = record["weights"], record["step"]
    if label not in ("raw", "ema") or type(step) is not int or step < 1:
        raise ValueError("Invalid selected step or weight label")
    name = f"steppe_{run}_{label}_step{step}.safetensors"
    if record["file"] != name:
        raise ValueError("Invalid selected checkpoint filename")
    return EXPORTS_DIRECTORY / name


def upload_verified(run: str, path: Path, manifest_name: str, record: dict) -> dict:
    """Verify every byte of an R2 checkpoint before recording its manifest."""
    client = get_s3_client()
    key = f"{run}/{path.name}"
    client.upload_file(str(path), CHECKPOINT_BUCKET, key)
    with closing(client.get_object(Bucket=CHECKPOINT_BUCKET, Key=key)["Body"]) as stream:
        checksum = hashlib.sha256()
        for block in stream.iter_chunks(chunk_size=8 * 1024**2):
            checksum.update(block)
    if checksum.hexdigest() != record["sha256"]:
        raise IOError(f"R2 digest mismatch for {key}")
    manifest = f"{run}/{manifest_name}"
    payload = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    client.put_object(
        Bucket=CHECKPOINT_BUCKET, Key=manifest, Body=payload, ContentType="application/json"
    )
    with closing(client.get_object(Bucket=CHECKPOINT_BUCKET, Key=manifest)["Body"]) as stream:
        if stream.read() != payload:
            raise IOError(f"R2 manifest mismatch for {run}")
    print("R2 SHA-256 verified", key, record["sha256"], flush=True)
    return record


def upload_selection(run: str) -> dict:
    record = selection(run)
    return upload_verified(run, check_record(run, record), "selected.json", record)


def restore_selection(run: str) -> dict:
    client = get_s3_client()
    with closing(
        client.get_object(Bucket=CHECKPOINT_BUCKET, Key=f"{run}/selected.json")["Body"]
    ) as stream:
        record = json.loads(stream.read())
    path = check_record(run, record)
    if not path.exists():
        download_checkpoint(run, path.name, path)
    verify_file(path, record["sha256"])
    paths = training_run_paths(run)
    paths.create()
    write_json(paths.root / "selected.json", record)
    return selection(run)


def check_bundle(run: str, path: Path, record: dict) -> None:
    """Check that the bundle, its manifest and the owning training run agree."""
    if not run or Path(run).name != run or record["file"] != path.name:
        raise ValueError("Invalid bundle name")
    if path.suffix != ".safetensors" or not path.name.startswith("steppe_rgba_"):
        raise ValueError("Expected a Steppe RGBA bundle")
    expected = DECODER_FORMAT if path.name.startswith("steppe_rgba_decoder_") else FORMAT
    if record["format"] != expected or record["bytes"] != path.stat().st_size:
        raise ValueError("Different bundle format or byte count")
    verify_file(path, record["sha256"])
    metadata = read_metadata(path, expected)
    if any(record[key] != value for key, value in metadata.items()):
        raise ValueError("Different metadata in the bundle and its manifest")
    owner = "alpha" if metadata["preset"] == "teacher" else "decoder"
    if metadata["weights"][owner]["run"] != run:
        raise ValueError("The bundle belongs to a different training run")


def upload_bundle(run: str, path: Path) -> dict:
    manifest = path.with_suffix(".json")
    record = json.loads(manifest.read_text())
    check_bundle(run, path, record)
    return upload_verified(run, path, manifest.name, record)


def restore_bundle(run: str, path: Path) -> dict:
    """Restore a VAE or decoder without requiring the training or probe directories."""
    manifest = path.with_suffix(".json")
    client = get_s3_client()
    with closing(
        client.get_object(Bucket=CHECKPOINT_BUCKET, Key=f"{run}/{manifest.name}")["Body"]
    ) as stream:
        record = json.loads(stream.read())
    if not path.exists():
        download_checkpoint(run, path.name, path)
    check_bundle(run, path, record)
    write_json(manifest, record)
    print("Verified restored VAE", path.name, record["sha256"], flush=True)
    return record
