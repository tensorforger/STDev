"""Cache full-image raw frozen posteriors for AR09 decoder-only comparisons."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    MODELS_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    research_run_directory,
)
from stdev.vaes.kvae_image_model import KVAEImage

SOURCE = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
CACHE = TRAINING_DATA_DIRECTORY / "ar09_frozen_8192"
COUNT = 8192
SHARD = 256
BATCH = 2
SOURCES = ("kvae", "0133")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_source() -> dict:
    names = json.loads((SOURCE / "manifest.json").read_text())
    assert len(names) == 49691 and len(set(names[:COUNT])) == COUNT and COUNT < 24680
    return dict(
        count=COUNT,
        shard=SHARD,
        source=digest(SOURCE / "manifest.json"),
        kvae=digest(MODELS_DIRECTORY / "KVAE-2D-3.0" / "model.safetensors"),
        **{
            "0133": digest(
                research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
            )
        },
    )


def encoder(name: str) -> torch.nn.Module:
    if name == "kvae":
        model = KVAEImage.from_directory(MODELS_DIRECTORY / "KVAE-2D-3.0").encoder
        return model.requires_grad_(False).eval().cuda().bfloat16()
    assert name == "0133"
    return (
        load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0133.py")
        .load(False)
        .encoder.requires_grad_(False)
    )


class Images:
    def __init__(self) -> None:
        self.arrays = [np.load(path, mmap_mode="r") for path in sorted(SOURCE.glob("*.npy"))]
        self.ends = np.cumsum([len(x) for x in self.arrays])
        assert self.ends[-1] == 49691
        self.original = (
            np.load(
                TRAINING_DATA_DIRECTORY / "ar09_steppe_20k" / "0133" / "1024.npy", mmap_mode="r"
            )
            if (TRAINING_DATA_DIRECTORY / "ar09_steppe_20k" / "0133" / "1024.npy").is_file()
            else None
        )

    def batch(self, start: int) -> np.ndarray:
        """Get adjacent [B,1024,1024,3] RGB byte images including at shard boundaries."""
        values = []
        for row in range(start, start + BATCH):
            shard = int(self.ends.searchsorted(row, side="right"))
            values.append(self.arrays[shard][row - (self.ends[shard - 1] if shard else 0)])
        return np.stack(values)


@torch.inference_mode()
def encode(model: torch.nn.Module, images: np.ndarray) -> np.ndarray:
    """Original RGB bytes [B,1024,1024,3] to raw mean and clamped log variance in [B,128,128,64] FP16."""
    source = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255
    mean, variance = model(source.mul(2).sub(1).bfloat16()).float().chunk(2, dim=1)
    result = torch.cat([mean, variance.clamp(-18, 2)], dim=1)
    assert result.shape == (len(images), 64, 128, 128)
    return result.permute(0, 2, 3, 1).contiguous().half().cpu().numpy()


def verify(name: str, start: int, encoded: np.ndarray, inputs: Images) -> None:
    assert np.isfinite(encoded).all()
    if name == "0133" and inputs.original is not None:
        expected = inputs.original[start : start + len(encoded)].transpose(0, 2, 3, 1)
        error = np.mean(np.square(encoded[..., :32].astype(np.float32) - expected)) ** 0.5
        assert error < 0.005, error


def save(name: str, part: int, model: torch.nn.Module, inputs: Images, identity: dict) -> None:
    root = CACHE / name
    root.mkdir(exist_ok=True, parents=True)
    target = root / f"{part:03d}.npy"
    meta = target.with_suffix(".json")
    if target.exists() and meta.exists():
        record = json.loads(meta.read_text())
        assert record["identity"] == identity and record["sha256"] == digest(target)
        return
    lock = target.with_suffix(".lock")
    try:
        lock.mkdir()
    except FileExistsError:
        return
    try:
        if target.exists() and meta.exists():
            return
        started = time.monotonic()
        temporary = target.with_suffix(".tmp")
        output = np.lib.format.open_memmap(
            temporary, "w+", dtype=np.float16, shape=(SHARD, 128, 128, 64)
        )
        moments = []
        for offset in range(0, SHARD, BATCH):
            start = part * SHARD + offset
            prediction = encode(model, inputs.batch(start))
            if offset == 0:
                verify(name, start, prediction, inputs)
            output[offset : offset + BATCH] = prediction
            moments.append(prediction[:, ::8, ::8].astype("f4"))
        output.flush()
        del output
        temporary.replace(target)
        mean, logvar = np.split(np.concatenate(moments), 2, axis=-1)
        summary = dict(
            identity=identity,
            start=part * SHARD,
            sha256=digest(target),
            mean_rms=float(np.mean(mean**2) ** 0.5),
            logvar=float(logvar.mean()),
            std=float(np.exp(logvar * 0.5).mean()),
            seconds=time.monotonic() - started,
        )
        meta.write_text(json.dumps(summary, indent=2, allow_nan=False))
        print(
            name,
            part,
            round(summary["seconds"], 2),
            round(summary["mean_rms"], 3),
            round(summary["std"], 4),
            flush=True,
        )
    finally:
        lock.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    identity = validate_source()
    if args.finish:
        for name in SOURCES:
            records = []
            for part in range(COUNT // SHARD):
                root = CACHE / name
                row = json.loads((root / f"{part:03d}.json").read_text())
                assert row["identity"] == identity and row["start"] == part * SHARD
                data = np.load(root / f"{part:03d}.npy", mmap_mode="r")
                assert data.shape == (SHARD, 128, 128, 64) and data.dtype == np.float16
                records.append(row)
            print(
                name,
                sum(r["seconds"] for r in records),
                np.mean([r["mean_rms"] for r in records]),
                np.mean([r["std"] for r in records]),
            )
            (CACHE / name / "manifest.json").write_text(
                json.dumps(dict(identity=identity, parts=records), indent=2)
            )
        return
    inputs = Images()
    models = {name: encoder(name) for name in SOURCES}
    if args.check:
        for name, model in models.items():
            first = inputs.batch(0)
            a = encode(model, first)
            verify(name, 0, a, inputs)
            raw = encode(model, first)
            np.testing.assert_array_equal(a, raw)
            started = time.monotonic()
            for step in range(3):
                verify(name, step * BATCH, encode(model, inputs.batch(step * BATCH)), inputs)
            print(
                name,
                round((time.monotonic() - started) * 1000 / (3 * BATCH), 2),
                "ms/image",
                torch.cuda.max_memory_allocated() // 2**20,
                "MiB",
                "mu,logvar,sigma",
                a[..., :32].astype("f4").std(),
                a[..., 32:].astype("f4").mean(),
                np.exp(a[..., 32:].astype("f4") * 0.5).mean(),
                flush=True,
            )
        return
    for part in range(COUNT // SHARD):
        for name in SOURCES:
            save(name, part, models[name], inputs, identity)
    print("Shard work complete", args.rank, flush=True)


if __name__ == "__main__":
    main()
