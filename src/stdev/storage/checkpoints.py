"""
Checkpoint files of pipeline runs: local lookup and background upload to R2 (`<bucket>/<run_name>/<file>`), keeping
only the newest uploads per run.
"""

import os
import threading
from pathlib import Path

from stdev.storage.client import get_s3_client

CHECKPOINT_BUCKET = "checkpoints"


def latest_checkpoint(checkpoints_directory: Path, pattern: str = "checkpoint_*.pt") -> Path | None:
    checkpoints = sorted(checkpoints_directory.glob(pattern))
    return checkpoints[-1] if checkpoints else None


def upload_checkpoint(local_path: Path, run_name: str, bucket: str, kept_uploads: int, delete_local: bool) -> None:
    """
    Uploads one checkpoint and deletes older remote `.pt` files of the run beyond `kept_uploads`.
    Failures are logged, never raised.
    """
    try:
        client = get_s3_client()
        prefix = f"{run_name}/"
        client.upload_file(str(local_path), bucket, prefix + local_path.name)
        listed = client.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])
        remote_checkpoints = sorted(item["Key"] for item in listed if item["Key"].endswith(".pt"))
        for key in remote_checkpoints[:-kept_uploads]:
            client.delete_object(Bucket=bucket, Key=key)
        print(f"upload: {local_path.name} -> s3://{bucket}/{prefix}", flush=True)
    except Exception as error:
        print(f"upload: {local_path.name} failed: {error!r}", flush=True)
    finally:
        if delete_local:
            local_path.unlink(missing_ok=True)


def start_checkpoint_upload(
    checkpoint_path: Path, run_name: str, bucket: str = CHECKPOINT_BUCKET, kept_uploads: int = 2
) -> threading.Thread:
    """
    Hard links the checkpoint into `<checkpoints>/upload/` (so local pruning cannot delete it mid upload) and
    uploads the link in a daemon thread.
    """
    upload_directory = checkpoint_path.parent / "upload"
    upload_directory.mkdir(exist_ok=True)
    linked_path = upload_directory / checkpoint_path.name
    linked_path.unlink(missing_ok=True)
    os.link(checkpoint_path, linked_path)
    thread = threading.Thread(
        target=upload_checkpoint, args=(linked_path, run_name, bucket, kept_uploads, True), daemon=True
    )
    thread.start()
    return thread


def download_checkpoint(run_name: str, file_name: str, destination: Path, bucket: str = CHECKPOINT_BUCKET) -> Path:
    """
    Downloads `<bucket>/<run_name>/<file_name>` to `destination` (a file path); skips existing files of equal size.
    """
    client = get_s3_client()
    key = f"{run_name}/{file_name}"
    remote_size = client.head_object(Bucket=bucket, Key=key)["ContentLength"]
    if destination.exists() and destination.stat().st_size == remote_size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    client.download_file(bucket, key, str(temporary_path))
    temporary_path.replace(destination)
    return destination


def list_remote_checkpoints(run_name: str, bucket: str = CHECKPOINT_BUCKET) -> list[str]:
    """
    returns:
        file names of the run's `.pt` checkpoints in the bucket, oldest first (names sort by step)
    """
    client = get_s3_client()
    listed = client.list_objects_v2(Bucket=bucket, Prefix=f"{run_name}/").get("Contents", [])
    return sorted(item["Key"].removeprefix(f"{run_name}/") for item in listed if item["Key"].endswith(".pt"))
