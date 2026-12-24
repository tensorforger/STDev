"""Cache raw Ay RGB teacher means beside audited native training shards."""

import argparse
import fcntl
import hashlib
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from stdev.paths import TRAINING_DATA_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import TEACHER
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_ar12 import PHOTOS, TRAIN, encode

MIX = TRAINING_DATA_DIRECTORY / "taiga_mix"


class Teacher:
    """Only the frozen RGB encoder of the high-effort Ay model."""

    def __init__(self) -> None:
        self.name = "ay"
        self.axis = False
        self.rgb = SteppeRGBAVAE(TEACHER).model.rgb
        del self.rgb.decoder

    def __call__(self, pixels: torch.Tensor) -> torch.Tensor:
        """CUDA RGB [B,3,H,W] in [0,1] to FP32 raw means [B,32,H/8,W/8]."""
        return self.rgb.encode(pixels)[:, :, 0]


def batches(names: list[str]) -> Iterator[tuple[Path, Path]]:
    """Pair only training RGB paths with their existing FLUX.2 shard metadata."""
    if "photos" in names:
        for index in range(32):
            yield PHOTOS / f"{index:03d}.npy", TRAIN / f"flux_{index:03d}.json"
    for record in json.loads((MIX / "index.json").read_text()):
        path = MIX / record["path"]
        if path.parent.name in names:
            native = path.with_name(path.name.replace("rgb_", "flux_"))
            yield path, native.with_suffix(".json")


def final_path(native: Path) -> Path:
    """Use the same suffix as the native 32-channel shard."""
    return native.with_name(native.name.replace("flux_", "ay_")).with_suffix(".npy")


def verify(native: Path, output: Path, teacher_digest: str) -> int:
    reference = json.loads(native.read_text())
    other = json.loads(output.with_suffix(".json").read_text())
    if any(reference[key] != other[key] for key in ("source", "outputs", "sha256", "dtype")):
        raise ValueError(f"RGB indices or shapes differ in {output}")
    if other["teacher_sha256"] != teacher_digest:
        raise ValueError(f"Teacher checkpoint changed for {output}")
    data = np.load(output, mmap_mode="r")
    if data.dtype != np.float16 or list(data.shape) != reference["outputs"]:
        raise ValueError(output)
    return len(data)


@torch.inference_mode()
def run(names: list[str], seconds: int, check: bool) -> None:
    started = time.monotonic()
    with TEACHER.open("rb") as file:
        teacher_digest = hashlib.file_digest(file, "sha256").hexdigest()
    encoder = None
    count = 0
    for path, native in batches(names):
        output = final_path(native)
        if check:
            count += verify(native, output, teacher_digest)
            continue
        if seconds and time.monotonic() - started >= seconds:
            break
        with output.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            manifest = output.with_suffix(".json")
            if (
                output.exists()
                and manifest.exists()
                and "teacher_sha256" in json.loads(manifest.read_text())
            ):
                verify(native, output, teacher_digest)
                continue
            if encoder is None:
                encoder = Teacher()
            reference = json.loads(native.read_text())
            if reference["source"] != path.name:
                raise ValueError(native)
            encode(encoder, path, output, reference["outputs"][0])
            record = json.loads(manifest.read_text())
            record["teacher_sha256"] = teacher_digest
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, indent=2) + "\n")
            temporary.replace(manifest)
            count += verify(native, output, teacher_digest)
    print(
        "verified" if check else "encoded",
        count,
        "images in",
        round(time.monotonic() - started, 1),
        "s",
        flush=True,
    )


def main() -> None:
    choices = ("photos", "4klsdb", "relaion", "danbooru", "prism")
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", choices=choices, nargs="+", default=list(choices))
    parser.add_argument(
        "--seconds", type=int, default=0, help="Stop taking new shards after this time"
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.names, args.seconds, args.verify)


if __name__ == "__main__":
    main()
