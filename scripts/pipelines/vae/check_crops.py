"""Test spatial alignment, source mixing and both differentiable losses on CPU."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from stdev.paths import DEV_DIRECTORY
from stdev.pipelines.vae.alpha import AlphaCodec
from stdev.pipelines.vae.alpha_training import AlphaBatches, alpha_loss
from stdev.pipelines.vae.batches import read_array
from stdev.pipelines.vae.decoder import decoder_for
from stdev.pipelines.vae.distillation import objective
from stdev.pipelines.vae.layers import groups
from stdev.pipelines.vae.model import digest
from stdev.pipelines.vae.pairs import SIZES, TeacherBatches, record_path, validate, work
from stdev.pipelines.vae.selection import write_json

sys.path.insert(0, str(Path(__file__).parent))
from cache_pairs import commit


def coordinates(side: int, count: int, offset: int) -> np.ndarray:
    """Distinct row, column and sample markers on the latent grid."""
    y, x = np.indices((side // 8, side // 8))
    return ((y[None] * 71 + x[None] * 31 + np.arange(count)[:, None, None] + offset) % 251).astype(
        np.uint8
    )


def fields(source: str, side: int, count: int) -> dict[str, np.ndarray]:
    """Markers repeat exactly over each corresponding 8×8 output block."""
    result = {}
    codes = []
    if not source.startswith("opaque"):
        color = coordinates(side, count, 19)
        codes.append(np.repeat(color[..., None], 32, axis=3))
        result["rgb"] = np.repeat(color.repeat(8, axis=1).repeat(8, axis=2)[..., None], 3, axis=3)
    if source.startswith("opaque") or source == "layers":
        gray = (coordinates(side, count, 131).astype(np.float32) / 125 - 1).astype(np.float16)
        codes.append(np.repeat(gray[..., None], 16, axis=3))
        result["gray"] = gray.repeat(8, axis=1).repeat(8, axis=2)[..., None]
    result["codes"] = np.concatenate(codes, axis=3).astype(np.float16)
    return result


def cache(root: Path) -> None:
    root.mkdir(exist_ok=True)
    counts = dict(zip(SIZES, (32, 32, 32, 192), strict=True))
    selected = [int(index) for group in groups() for index in group[:8]]
    plan = dict(version=1, subjects=selected, counts=counts, smoke=True)
    write_json(root / "plan.json", plan)
    checksum = digest(root / "plan.json")
    for key in work(plan) + [("opaque_1024", 0, 1), ("opaque_640", 0, 1)]:
        name, index, count = key
        side = SIZES[name] if name in SIZES else int(name.split("_")[1])
        arrays = fields(name, side, count)
        commit(record_path(root, name, index), key, arrays, arrays["codes"], checksum)
    validate(root, plan, True)
    write_json(root / "manifest.json", plan)


def batches(base: Path) -> None:
    sources = [TeacherBatches("sample", rank, 4) for rank in range(4)]
    for step in (0, 1, 2, 3, 7, 12, 1234567):
        for sampler in sources:
            bucket, rgb, gray, codes, counts = sampler[step]
            assert bucket == 0 and counts.tolist() == [2, 1, 1]
            assert torch.equal(rgb[:, ::8, ::8, 0].half(), codes[:, :, :, 0])
            assert torch.equal(rgb[:, 7::8, 7::8, 0].half(), codes[:, :, :, 0])
            assert torch.equal(gray[:, ::8, ::8, 0], codes[:, :, :, 32])
            assert torch.equal(gray[:, 7::8, 7::8, 0], codes[:, :, :, 32])
            assert torch.equal(codes, sampler[step][3])
    print("Aligned RGB and gray crops and deterministic restart", flush=True)
    for name in ("wit", "preview"):
        decoder = decoder_for(name, tiny=True)
        values = objective(decoder, (rgb, gray, codes / 125 - 1), None, 0.6)
        values[0].backward()
        assert values.isfinite().all() and all(
            p.grad is not None and p.grad.isfinite().all() for p in decoder.parameters()
        )
    print("Finite decoder objectives and gradients", flush=True)
    path = base / "sample" / "manifest.json"
    changed = json.loads(path.read_text())
    changed["version"] = 0
    try:
        validate(path.parent, changed, False)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched cache accepted")
    read_array.cache_clear()


def alpha() -> None:
    samplers = [AlphaBatches(process) for process in range(4)]
    seen = set()
    for step in range(128):
        samples = [data[step] for data in samplers]
        assert len({index for index, *_ in samples}) == 1
        for index, pixels, counts in samples:
            seen.add(index)
            assert pixels[: len(pixels) // 2].eq(255).all()
            assert int(counts.sum()) == len(pixels)
    assert seen == set(range(4))
    model = AlphaCodec(tiny=True)
    values = alpha_loss(model, (pixels,))
    values[0].backward()
    assert values.isfinite().all() and all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    print("All alpha buckets, controls and finite gradients", flush=True)


def main() -> None:
    torch.manual_seed(17)
    DEV_DIRECTORY.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="vae_crop_test_", dir=DEV_DIRECTORY) as folder:
        base = Path(folder)
        cache(base / "sample")
        with patch("stdev.pipelines.vae.pairs.PAIR_CACHE_DIRECTORY", base):
            batches(base)
    alpha()


if __name__ == "__main__":
    main()
