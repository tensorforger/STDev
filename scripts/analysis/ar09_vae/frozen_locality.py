"""Audit exact decoder locality and aligned overlapping crops at native Axis scale."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.latent_upscale import SUITES
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import get_vae, write_json
from frozen_curve import NAMES, PARENT, ROOT, payload, verify


def dependency(depth: int) -> int:
    """Trace one aligned 256-pixel output core backwards to the latent grid, including every kernel."""
    left, right = 0, 255
    for radius in (3, 3, 1):
        left, right = left // 2 - radius, right // 2 + radius
    for layer in reversed(range(depth)):
        offset = (layer % 2) * 4
        left = ((left - 1 + offset) // 8) * 8 - offset
        right = ((right + 1 + offset) // 8) * 8 + 7 - offset
    assert -left == right - 31 and left % 8 == 0
    return -left


@torch.inference_mode()
def measure(name: str) -> dict:
    parent = PARENT[name]
    identity = verify(name)
    original = get_vae(parent).eval().requires_grad_(False)
    model = get_vae(name).eval().requires_grad_(False)
    depth = len(model.decoder[1])
    halo = dependency(depth)
    assert (depth, halo) in ((4, 24), (9, 40))
    reference = np.load(SUITES["flux2"].statistics_directory / "rgb.npy", mmap_mode="c")
    inputs = torch.from_numpy(reference[[350, 841]]).permute(0, 3, 1, 2).cuda().float() / 255
    source = original.encode(inputs)
    means = model.encode(inputs)
    assert means.shape == (2, 32, 1, 128, 128)
    torch.testing.assert_close(source, means, rtol=0, atol=0)
    full = model.decode(means)
    assert full.isfinite().all() and full.shape == (2, 3, 1024, 1024)
    shifted = []
    for axis in (-1, -2):
        changed = means.clone()
        changed.narrow(axis, 0, 8).zero_()
        delta = (model.decode(changed) - full).abs()
        near = delta.narrow(axis, 0, 64).amax().item()
        far = delta.narrow(axis, 960, 64).amax().item()
        assert near > 0 and far == 0
        shifted.append(dict(axis=axis, near=near, far=far))
    core = full[..., 384:640, 384:640]
    records = []
    for margin in range(0, halo + 1, 8):
        tile = slice(48 - margin, 80 + margin)
        changed = torch.zeros_like(means)
        changed[..., tile, tile] = means[..., tile, tile]
        delta = (model.decode(changed)[..., 384:640, 384:640] - core).abs()
        border = slice(margin * 8, (margin + 32) * 8)
        small = model.decode(means[..., tile, tile].contiguous())[..., border, border]
        error = (small - core).abs()
        records.append(
            dict(
                halo_pixels=margin * 8,
                fixed_max=delta.max().item(),
                crop_max=error.max().item(),
                crop_mean=error.mean().item(),
                bytes_changed=(
                    small.clamp(0, 1).mul(255).round() != core.clamp(0, 1).mul(255).round()
                )
                .float()
                .mean()
                .item(),
            )
        )
    assert records[-1]["fixed_max"] == 0
    result = dict(
        **identity,
        inputs=[350, 841],
        depth=depth,
        halo_pixels=halo * 8,
        codes=payload(means.cpu()),
        perturbations=shifted,
        tiles=records,
    )
    write_json(ROOT / "locality" / f"{name}.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    args = parser.parse_args()
    record = measure(args.name)
    print(args.name, record["perturbations"], record["tiles"][-1], flush=True)


if __name__ == "__main__":
    main()
