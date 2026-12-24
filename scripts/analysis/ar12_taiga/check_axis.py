"""Verify native layouts, benchmark identity and reference comparisons without a GPU."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import DEV_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.direct import LatentSpace
from stdev.vaes.vae import VAE

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
from axis import AXIS, DIGEST, REGISTERED, SOURCES, Native, compare, stock, validate, validate_cache


class Fixture(VAE):
    """Fixed block averages provide known means for image and single-frame video wrappers."""

    NAME = "average"

    def __init__(self, stride: int, video: bool) -> None:
        super().__init__(3, 3, stride, 1, video)
        self.scale = torch.nn.Parameter(torch.ones(()))

    def _encode(self, pixels: Tensor) -> Tensor:
        """[N,3,1,H,W] RGB in [0,1] to FP32 block averages [N,3,1,h,w]."""
        result = functional.avg_pool2d(pixels.squeeze(2), self.spatial_compression)
        return result.unsqueeze(2) * self.scale

    def _decode(self, latents: Tensor) -> Tensor:
        """[N,3,1,h,w] unit block averages to [N,3,1,H,W] FP32 RGB."""
        output = functional.interpolate(latents.squeeze(2), scale_factor=self.spatial_compression)
        return output.unsqueeze(2)


def check_fixture() -> None:
    """Check image and single-frame wrappers with uneven nested batches."""
    pixels = torch.rand(5, 3, 64, 96)
    for video in (False, True):
        for stride in (8, 16):
            space = LatentSpace("average", 3, stride)
            model = Native(Fixture(stride, video), space, 2)
            codes = model(pixels)
            expected = functional.avg_pool2d(pixels, stride)
            torch.testing.assert_close(codes, expected)
            function, info = stock(model, codes, False)
            assert not info["graph"]
            torch.testing.assert_close(
                function(codes), functional.interpolate(expected, scale_factor=stride)
            )
            assert not model.model.scale.requires_grad
    metrics = compare(
        [
            dict(name="a", latency_ms=20, psnr=30, patch_fid=2),
            dict(name="b", latency_ms=4, psnr=31, patch_fid=1.5),
        ]
    )
    assert metrics[1]["psnr_delta"] == 1 and metrics[1]["speedup"] == 5
    assert metrics[1]["patch_fid_delta"] == -0.5
    with tempfile.TemporaryDirectory(dir=DEV_DIRECTORY) as scratch:
        path = Path(scratch) / "test.npy"
        meta = dict(outputs=[1000, 3, 64, 64], sha256=DIGEST, dtype="float32")
        np.save(path, np.zeros((1, 3, 64, 64), dtype=np.float32))
        for item in (meta, meta | dict(sha256="incorrect"), meta | dict(dtype="float16")):
            path.with_suffix(".json").write_text(json.dumps(item))
            try:
                validate_cache(path, space)
            except ValueError:
                continue
            raise AssertionError(item)


def check_inputs() -> None:
    for source, (channels, stride) in SOURCES.items():
        path = AXIS / f"{source}.npy"
        if path.is_file():
            codes = validate_cache(path, LatentSpace(source, channels, stride))
            assert torch.isfinite(codes[:8]).all()
            print("Verified", source, tuple(codes.shape), flush=True)


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(917)
    check_fixture()
    check_inputs()
    for value in sys.argv[1:]:
        path = Path(value)
        source = next(vae for vae in REGISTERED if f"taiga_{REGISTERED[vae]}_" in path.name)
        space = validate(source, [path], None)
        for wrong in set(REGISTERED) - {source}:
            try:
                validate(wrong, [path], space.name)
            except ValueError:
                continue
            raise AssertionError(wrong)
        print(path.name, space)
    print("Axis checks passed")


if __name__ == "__main__":
    main()
