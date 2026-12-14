"""Check both local paths and the effect of decoding 128-pixel crops without surrounding context."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.latent_upscale import SUITES
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import get_vae, write_json
from frozen_curve import read
from frozen_locality import dependency
from noise import decode
from response_controls import BASE, ROOT, START, TRIALS, digest, weights
from response_perturb import OUTPUT, parts, teaching_path


def encoder_halo() -> int:
    """Trace the symmetric aligned margin needed for 32 latent sites through the 0133 encoder."""
    left, right = -3, 34
    left, right = (left // 8) * 8, (right // 8) * 8 + 7
    left, right = left - 2, right + 2
    for level in reversed(range(4)):
        left, right = left - 4, right + 4
        if level:
            left, right = 2 * left - 1, 2 * right + 1
    left, right = left - 1, right + 1
    return ((max(-left, right - 255) + 63) // 64) * 64


def locality(model: torch.nn.Module) -> dict:
    """Measure remote changes to a 256² output core in a local RGB model with stride eight."""
    reference = np.load(SUITES["flux2"].statistics_directory / "rgb.npy", mmap_mode="c")
    inputs = torch.from_numpy(reference[[350, 841]]).permute(0, 3, 1, 2).cuda().float() / 255
    z = model.encode(inputs)
    assert z.shape == (2, 32, 1, 128, 128)
    full = model.decode(z)
    assert full.isfinite().all() and full.shape == (2, 3, 1024, 1024)
    assert encoder_halo() == 192
    assert dependency(len(model.decoder[1])) == 24
    assert not any(
        isinstance(m, (torch.nn.GroupNorm, torch.nn.BatchNorm2d, torch.nn.InstanceNorm2d))
        for m in model.modules()
    )
    tests = {}
    for mode, x, y, operation in (
        ("encoder", inputs, z, model.encode),
        ("decoder", z, full, model.decode),
    ):
        results = []
        s, t = x.shape[-1] // 4, y.shape[-1] // 4
        core = y[..., 3 * t // 2 : 5 * t // 2, 3 * t // 2 : 5 * t // 2]
        for margin in range(0, 193, 64):
            start = 3 * s // 2 - margin * s // 256
            end = 5 * s // 2 + margin * s // 256
            crop = x[..., start:end, start:end].contiguous()
            changed = torch.zeros_like(x)
            changed[..., start:end, start:end] = crop
            fixed = operation(changed)[..., 3 * t // 2 : 5 * t // 2, 3 * t // 2 : 5 * t // 2]
            left = margin * t // 256
            small = operation(crop)[..., left : left + t, left : left + t]
            results.append(
                dict(
                    margin=margin,
                    fixed_max=float((fixed - core).abs().max()),
                    crop_max=float((small - core).abs().max()),
                    crop_rms=float((small - core).square().mean().sqrt()),
                )
            )
        assert results[0]["fixed_max"] > 0 and results[-1]["fixed_max"] == 0
        tests[mode] = results
    return tests


def patches(z: torch.Tensor) -> torch.Tensor:
    """Extract four complete 1/8-square patches per [B,C,H,H] tensor in latent or pixel units."""
    size = z.shape[-1] // 8
    return torch.cat(
        [
            z[..., y * size : (y + 1) * size, x * size : (x + 1) * size]
            for y in (2, 5)
            for x in (2, 5)
        ]
    ).contiguous()


def squared(a: torch.Tensor, b: torch.Tensor) -> list:
    """Byte-scale per-crop MSE of two clipped [B,3,128,128] RGB batches in [0,1]."""
    return ((a - b) * 255).square().mean((1, 2, 3)).cpu().tolist()


@torch.no_grad()
def isolated(name: str, smoke: bool) -> None:
    start = time.monotonic()
    info = read(OUTPUT / "data.json")
    teacher = read(OUTPUT / "teacher.json")
    assert teacher["weights"] == digest(weights(BASE))
    vae = get_vae(name).eval().requires_grad_(False)
    parent = get_vae(BASE).eval().requires_grad_(False)
    tests = locality(vae)
    stats = {
        mode: {k: [] for k in ("native", "small", "teacher_context", "student_context")}
        for mode in ("clean", "full")
    }
    for i in range(0, 4 if smoke else 128, 4):
        edits = parts(i, info)
        target = torch.load(teaching_path(i), map_location="cpu", weights_only=True, mmap=True)[
            "images"
        ]
        for mode, record in stats.items():
            z = edits[mode].cuda()
            part = patches(z)
            teacher_full = patches(target[mode]).cuda()
            student_full = patches(decode(vae, z))
            teacher_small = decode(parent, part)
            student_small = decode(vae, part)
            record["native"].extend(squared(student_full, teacher_full))
            record["small"].extend(squared(student_small, teacher_small))
            record["teacher_context"].extend(squared(teacher_small, teacher_full))
            record["student_context"].extend(squared(student_small, student_full))
    summary = {
        k: {key: float(np.mean(x) ** 0.5) for key, x in row.items()} for k, row in stats.items()
    }
    print(
        name,
        tests["encoder"][-1],
        tests["decoder"][-1],
        summary,
        round(time.monotonic() - start, 1),
        flush=True,
    )
    if not smoke:
        write_json(
            ROOT / "locality" / f"{name}.json",
            dict(
                name=name,
                weights=digest(weights(name)),
                source=teacher["source"],
                rows=info["rows"],
                tests=tests,
                values=stats,
                rms=summary,
                seconds=time.monotonic() - start,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(START, *TRIALS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    isolated(args.name, args.smoke)
