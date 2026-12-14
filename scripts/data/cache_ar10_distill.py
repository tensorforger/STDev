"""Cache training opacity means and rendered teacher alpha for decoder-only experiments."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import DEV_DIRECTORY, RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))
from interface import TRAIN

BATCH = 16
GROUPS = ("text", "art", "cutout", "soft", "effects", "fur")
SEED = 1382


def signature(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select(rows: list[dict], views: int, smoke: bool) -> np.ndarray:
    """Choose one deterministic view or all four for each training layer, returning [N,3] row, view, group."""
    groups = np.array([GROUPS.index(r["kind"]) for r in rows])
    subjects = np.arange(len(rows))
    options = np.random.default_rng(SEED).integers(4, size=len(rows))
    if smoke:
        subjects = np.concatenate([np.flatnonzero(groups == key)[:8] for key in range(len(GROUPS))])
    if views == 1:
        selected = options[subjects]
    else:
        selected = np.tile(np.arange(4), len(subjects))
        subjects = subjects.repeat(4)
    indices = np.stack((subjects, selected, groups[subjects]), 1)
    return np.concatenate([indices, np.array([[-1, -1, len(GROUPS)]])], 0).astype(np.int32)


@torch.inference_mode()
def prepare(name: str, views: int, smoke: bool) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    assert config.SPLIT and config.FROZEN and config.PREVIOUS == "0133"
    assert config.DECODER_FLOW == config.ENCODER_FLOW == "none"
    checksum = signature(experiment.directory() / "checkpoints" / "model.pt")
    manifest = TRAIN / "manifest.json"
    location = DEV_DIRECTORY / "ar10_rgba" / "smoke_cache" if smoke else TRAINING_DATA_DIRECTORY
    destination = location / f"ar10_distill_{name}_{views}"
    settings = dict(
        teacher=name,
        weights=checksum,
        source=signature(manifest),
        seed=SEED,
        views=views,
        smoke=smoke,
        dtype="bf16",
        posterior="mean",
        hff=None,
        width=config.EXTRA,
    )
    summary = destination / "manifest.json"
    if summary.exists():
        record = json.loads(summary.read_text())
        assert record["settings"] == settings
        for key, digest in record["files"].items():
            assert signature(destination / key) == digest
        print("verified", name, views, record["count"], flush=True)
        return
    inputs = np.load(TRAIN / "rgba.npy", mmap_mode="r")
    rows = json.loads(manifest.read_text())["assets"]
    assert inputs.shape == (len(rows), 4, 256, 256, 4)
    chosen = select(rows, views, smoke)
    model = experiment.load().requires_grad_(False).eval()
    destination.mkdir(exist_ok=True, parents=True)
    metadata = destination / "rows.npy"
    np.save(metadata, chosen)
    codes = np.lib.format.open_memmap(
        destination / "latents.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(chosen), config.EXTRA, 32, 32),
    )
    images = np.lib.format.open_memmap(
        destination / "teacher.npy", mode="w+", dtype=np.uint8, shape=(len(chosen), 256, 256)
    )
    hashes = ["rows.npy", "latents.npy", "teacher.npy"]
    start = time.monotonic()
    checks = 0
    for first in range(0, len(chosen), BATCH):
        examples = chosen[first : first + BATCH]
        stored = len(examples)
        if stored < BATCH:
            examples = np.pad(examples, ((0, BATCH - stored), (0, 0)), mode="edge")
        values = inputs[examples[:, 0], examples[:, 1]].copy()
        values[examples[:, 0] < 0] = 255
        batch = torch.from_numpy(values).cuda().permute(0, 3, 1, 2).float() / 255
        z = model.alpha.encode((2 * batch[:, 3:] - 1).bfloat16())[0]
        assert torch.equal(z, z.half().float()) and z.isfinite().all()
        side = model.alpha.decode(z.bfloat16()).float() * 0.5 + 0.5
        assert side.isfinite().all()
        alpha = side.clamp(0, 1).mul(255).round().byte()
        if first == 0 or first + stored == len(chosen):
            full = model.encode(batch)
            assert torch.equal(full[:, 32:, 0], z)
            output = model.decode(full)[:, 3:].clamp(0, 1).mul(255).round().byte()
            torch.testing.assert_close(output, alpha, atol=0, rtol=0)
            checks += stored
        codes[first : first + stored] = z[:stored].half().cpu().numpy()
        images[first : first + stored] = alpha[:stored, 0].cpu().numpy()
    codes.flush()
    images.flush()
    del codes, images
    seconds = time.monotonic() - start
    files = {key: signature(destination / key) for key in hashes}
    sizes = np.bincount(chosen[:, 2]).tolist()
    assert sizes[-1] == 1 and min(sizes) > 0
    report = dict(
        settings=settings,
        files=files,
        count=len(chosen),
        sizes=sizes,
        checked=checks,
        seconds=seconds,
        group_order=[*GROUPS, "opaque"],
    )
    summary.with_suffix(".tmp").write_text(json.dumps(report, indent=2, allow_nan=False))
    summary.with_suffix(".tmp").replace(summary)
    print("prepared", name, views, len(chosen), sizes, checks, round(seconds, 2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--views", type=int, choices=(1, 4), default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prepare(args.name, args.views, args.smoke)


if __name__ == "__main__":
    main()
