"""Verify ordered image capture and the paired seed decomposition against direct statistics."""

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from stdev.paths import DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm import RGBRecorder
from seed_variation import aggregate, breakdown


def recording(directory: Path) -> None:
    rng = np.random.default_rng(120)
    data = rng.integers(0, 256, (17, 48, 64, 3), dtype=np.uint8)
    path = directory / "repeated.npy"
    prediction = torch.from_numpy(data).permute(0, 3, 1, 2).float().div(255)
    writer = RGBRecorder(path, data.shape)
    writer.add(0, prediction[:8])
    for fail in (
        lambda: writer.add(4, prediction[4:8]),
        writer.finish,
        lambda: writer.add(8, prediction[8:10, :, :1]),
    ):
        try:
            fail()
        except ValueError:
            continue
        raise AssertionError("Accepted an incomplete or out-of-order array")
    assert not path.exists()
    for i in (8, 16):
        writer.add(i, prediction[i : i + 8])
    assert writer.finish() == hashlib.sha256(data).hexdigest()
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), data)
    try:
        RGBRecorder(path, data.shape)
    except FileExistsError:
        return
    raise AssertionError("Overwrote an existing array")


def errors() -> None:
    rng = np.random.default_rng(121)
    target = rng.integers(0, 256, (40, 64, 96, 3), dtype=np.uint8)
    values = rng.integers(0, 256, (3, *target.shape), dtype=np.uint8)
    result = breakdown(values, target)
    rgb = values.astype(np.float64) - target
    low = rgb.reshape(3, 40, 2, 32, 3, 32, 3).mean((3, 5))
    expected = -10 * np.log10(np.square(rgb / 255).mean((2, 3, 4)))
    np.testing.assert_allclose(result["psnr"], expected, rtol=0, atol=1e-10)
    for prefix, fields in (("", rgb), ("block_", low)):
        np.testing.assert_allclose(result[prefix + "mse"], np.square(fields).mean((0, 2, 3, 4)))
        expected_variance = fields.var(axis=0, ddof=1).mean((1, 2, 3))
        np.testing.assert_allclose(result[prefix + "variance"], expected_variance, rtol=1e-12)
        direct = np.square(fields.mean(0)).mean((1, 2, 3))
        np.testing.assert_allclose(
            direct + 2 * expected_variance / 3, result[prefix + "mse"], rtol=1e-12
        )
    constant = np.repeat(values[:1], 3, axis=0)
    fixed = aggregate(breakdown(constant, target), np.arange(len(target)))
    assert fixed["psnr_range"] == fixed["rgb"]["pair_rms"] == fixed["block_rgb"]["share"] == 0
    simple = np.full_like(values, 128)
    simple[0] -= 4
    simple[2] += 4
    actual = aggregate(breakdown(simple, np.full_like(target, 125)), np.arange(len(target)))
    for field in ("rgb", "block_rgb"):
        assert actual[field]["seed_sigma"] == 4
        assert np.isclose(actual[field]["share"], 16 / (9 + 32 / 3))
        assert np.isclose(actual[field]["pair_rms"], np.sqrt(32))


if __name__ == "__main__":
    with TemporaryDirectory(dir=DEV_DIRECTORY) as root:
        recording(Path(root))
    errors()
    print("Ordered RGB, digest, partial-batch checks, pixel and block variance identities passed")
