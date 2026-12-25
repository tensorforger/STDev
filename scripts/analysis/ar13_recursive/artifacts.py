"""Preserve checked AR13 model exports and original fine-tunes in a private, versioned R2 prefix."""

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from stdev.paths import EXPORTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY
from stdev.storage.checkpoints import CHECKPOINT_BUCKET, download_checkpoint
from stdev.storage.client import get_s3_client

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import COMMIT

RUNS = RESEARCH_OUTPUTS_DIRECTORY / "ar13_recursive"
PACKAGE = EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(directory: Path) -> dict[str, tuple[Path, str]]:
    """Match the ComfyUI files to the native training weights that produced them."""
    manifest = directory / "manifest.json"
    package = json.loads(manifest.read_text())
    if package["runtime"] != COMMIT or not package["models"]:
        raise ValueError(manifest)
    files = {}
    parents = 0
    for key, item in sorted(package["models"].items()):
        weights = item.get("weights", "ema")
        component = "upscaler" if key.startswith("ay_") else "translator"
        filename = item["name"]
        if (
            Path(filename).name != filename
            or not filename.endswith(".safetensors")
            or weights not in ("raw", "ema", "early", "middle", "peer_raw", "peer_ema")
            or (component != "translator" and weights.startswith("peer_"))
            or int(item["run"]) < 0
        ):
            raise ValueError(key)
        native = f"run_{int(item['run']):04d}/checkpoints/{component}_{weights}.safetensors"
        files["exports/" + filename] = (directory / filename, item["sha256"])
        files["research/" + native] = (RUNS / native, item["source_sha256"])
        if manual := item.get("manual_detail"):
            parent = int(manual["parent"])
            kind = manual["weights"]
            if (
                component != "upscaler"
                or not 0 <= parent < int(item["run"])
                or kind not in ("raw", "ema", "early", "middle")
            ):
                raise ValueError((key, manual))
            ancestor = f"run_{parent:04d}/checkpoints/upscaler_{kind}.safetensors"
            files["research/" + ancestor] = (RUNS / ancestor, manual["parent_sha256"])
            parents += 1
    if len(files) != 2 * len(package["models"]) + parents:
        raise ValueError("Overlapping paths")
    files["manifest.json"] = (manifest, sha256(manifest))
    return files


def upload(client: Any, prefix: str, filename: str, local: Path, digest: str) -> None:
    """A content check precedes every new object. Never replace a distinct object."""
    request = dict(Bucket=CHECKPOINT_BUCKET, Key=f"{prefix}/{filename}")
    try:
        head = client.head_object(**request)
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
        with local.open("rb") as stream:
            client.put_object(
                **request,
                Body=stream,
                ContentLength=local.stat().st_size,
                Metadata={"sha256": digest},
                IfNoneMatch="*",
            )
        head = client.head_object(**request)
    if head["Metadata"].get("sha256") != digest or head["ContentLength"] != local.stat().st_size:
        raise FileExistsError(request["Key"])


def verify(client: Any, prefix: str, file: str, expected: str) -> None:
    """Read every byte back through the storage API rather than trusting multipart ETags."""
    response = client.get_object(Bucket=CHECKPOINT_BUCKET, Key=f"{prefix}/{file}")
    checksum = hashlib.sha256()
    with closing(response["Body"]) as body:
        for block in body.iter_chunks(chunk_size=8 << 20):
            checksum.update(block)
    if checksum.hexdigest() != expected:
        raise ValueError((file, "Remote hash mismatch"))


def restore(prefix: str, key: str, path: Path, expected: str) -> None:
    """Restore only manifest-listed paths. Keep existing files intact if their contents differ."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".restoring")
        download_checkpoint(prefix, key, pending)
        if sha256(pending) != expected:
            pending.unlink()
            raise ValueError((path, "Download hash mismatch"))
        pending.replace(path)
    elif sha256(path) != expected:
        raise FileExistsError(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "store", "verify", "restore"))
    parser.add_argument("--directory", type=Path, default=PACKAGE)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--digest", help="Pinned SHA-256 of manifest.json, required for recovery")
    parser.add_argument(
        "--only", nargs="+", choices=("exports", "research"), default=["exports", "research"]
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not re.fullmatch("ar13_recursive_[a-z0-9_]+", args.prefix):
        raise ValueError(args.prefix)
    manifest = args.directory / "manifest.json"
    if args.action == "restore":
        if not args.digest:
            parser.error("Restore needs --digest from the result report")
        restore(args.prefix, "manifest.json", manifest, args.digest)
    files = records(args.directory)
    if args.digest and sha256(manifest) != args.digest:
        raise ValueError(manifest)
    client = get_s3_client() if args.action in ("store", "verify") else None

    def process(filename: str) -> None:
        local, digest = files[filename]
        if args.action == "restore":
            restore(args.prefix, filename, local, digest)
        if args.action in ("store", "check") and sha256(local) != digest:
            raise ValueError((local, "Local hash mismatch"))
        if args.action == "store":
            upload(client, args.prefix, filename, local, digest)
        if args.action in ("store", "verify"):
            verify(client, args.prefix, filename, digest)
        print(args.action, filename, digest[:16], flush=True)

    names = [k for k in files if k.split("/")[0] in args.only]
    if args.action == "store" and len(names) != len(files) - 1:
        parser.error("Store both copies for recoverability")
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(process, names))
    process("manifest.json")
    print(args.prefix, len(names), sha256(manifest), flush=True)


if __name__ == "__main__":
    main()
