"""Transfer full, immutable checkpoints to R2 and verify object metadata before unpinning."""

import argparse
import hashlib
import time
from pathlib import Path

from boto3.s3.transfer import TransferConfig

from stdev.pipelines.ayvae.pretrain.config import RUN, write_json
from stdev.storage.checkpoints import CHECKPOINT_BUCKET
from stdev.storage.client import get_s3_client
from stdev.training.run_paths import RunPaths, training_run_paths


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def transfer(paths: RunPaths, file: Path) -> None:
    client = get_s3_client()
    key = f"{paths.root.name}/{file.name}"
    size = file.stat().st_size
    checksum = digest(file)
    receipt = paths.root / "uploads" / f"{file.stem}.json"
    kwargs = dict(Bucket=CHECKPOINT_BUCKET, Key=key)
    try:
        existing = client.head_object(**kwargs)
    except client.exceptions.ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
        existing = None
    if existing is None:
        client.upload_file(
            str(file),
            CHECKPOINT_BUCKET,
            key,
            ExtraArgs={"Metadata": {"sha256": checksum}},
            Config=TransferConfig(multipart_chunksize=64 * 2**20, max_concurrency=6),
        )
    metadata = client.head_object(**kwargs)
    if metadata["ContentLength"] != size or metadata.get("Metadata", {}).get("sha256") != checksum:
        raise RuntimeError(f"R2 object mismatch for {key}")
    write_json(
        receipt,
        dict(key=key, bucket=CHECKPOINT_BUCKET, size=size, sha256=checksum, time=time.time()),
    )
    file.unlink()
    print("R2 verified", key, size, checksum, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=RUN)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    pending = paths.checkpoints / "upload"
    pending.mkdir(parents=True, exist_ok=True)
    while True:
        files = sorted(pending.glob("checkpoint_*.pt"))
        if files:
            for file in files:
                transfer(paths, file)
        elif args.once or (paths.control / "drain").exists():
            break
        else:
            time.sleep(3)


if __name__ == "__main__":
    main()
