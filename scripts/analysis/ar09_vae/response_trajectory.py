"""CPU reconstruction and code drift on the 24 full-size 4KLSDB continuation holdouts."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import frequency
from frozen_curve import ROOT as PREVIOUS
from frozen_curve import ROWS, TEMPORARY, payload, photos, prepare, psnr, read
from response_controls import BASE, ROOT, START, TRIALS, digest, load, weights, write_json
from seams import gradient_profile, phase_profile, summarize


def render(model: torch.nn.Module, z: torch.Tensor) -> torch.Tensor:
    """Raw FP32 [1,32,128,128] code to clipped FP32 RGB [1,3,1024,1024] in [0,1]."""
    return ((model.reconstruct(z.contiguous(memory_format=torch.channels_last)) + 1) * 0.5).clamp(
        0, 1
    )


def drift(old: torch.Tensor, new: torch.Tensor) -> dict:
    """Measure raw, affine and linear residuals on two sets of raw codes [24,32,128,128]."""

    def maps(z: torch.Tensor) -> torch.Tensor:
        """Transform [24,32,128,128] to per-photo standardized token rows [24,16384,32]."""
        return (
            ((z - old.mean((0, 2, 3), keepdim=True)) / old.std((0, 2, 3), keepdim=True))
            .movedim(1, -1)
            .reshape(len(old), -1, 32)
        )

    reference, updated = maps(old), maps(new)
    delta = updated - reference
    x, y = [z[::2].flatten(0, 1).double() for z in (reference, updated)]
    xt, yt = [z[1::2].flatten(0, 1).double() for z in (reference, updated)]
    centered = x - x.mean(0)
    target = y - y.mean(0)
    slopes = (centered * target).sum(0) / centered.square().sum(0)
    matrix = torch.linalg.solve(centered.T @ centered, centered.T @ target)
    affine = (xt - x.mean(0)) * slopes + y.mean(0)
    mixed = (xt - x.mean(0)) @ matrix + y.mean(0)
    return dict(
        rms=float(delta.square().mean().sqrt()),
        by_image=delta.square().mean((1, 2)).sqrt().tolist(),
        raw_test=float((xt - yt).square().mean().sqrt()),
        affine_test=float((affine - yt).square().mean().sqrt()),
        linear_test=float((mixed - yt).square().mean().sqrt()),
    )


@torch.inference_mode()
def measure(name: str, minute: int, smoke: bool) -> None:
    started = time.monotonic()
    path = TEMPORARY / f"{BASE}.pt"
    if not path.exists():
        prepare(BASE)
    cache = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    truth = photos()
    assert cache["rows"] == ROWS and cache["rgb"] == payload(truth)
    raw = cache["codes"]
    noise = torch.randn(raw.shape, generator=torch.Generator().manual_seed(7746))
    perturbed = raw + noise * raw.std((0, 2, 3), keepdim=True) * 0.1
    original = read(PREVIOUS / "curves" / "0141_30.json")
    assert original["noise"] == payload(noise) and original["codes"] == payload(raw)
    model = load(name, minute)
    moving = name in TRIALS[1:] and minute > 20
    results = {key: [] for key in ("paired", "fixed", "noise", "diff")}
    power = {key: [] for key in ("paired", "fixed")}
    gradients, phases, updated = [], [], []
    count = 2 if smoke else len(ROWS)
    for i in range(count):
        photo = truth[i : i + 1].permute(0, 3, 1, 2).float() / 255
        old = raw[i : i + 1]
        clean = render(model, old)
        altered = render(model, perturbed[i : i + 1])
        new = model.posterior(photo.mul(2).sub(1))[0].contiguous() if moving or i == 0 else old
        if not moving:
            torch.testing.assert_close(new, old, atol=2e-5, rtol=3e-5)
            new = old
        updated.append(new)
        paired = render(model, new) if moving else clean
        for key, image in (("fixed", clean), ("paired", paired)):
            results[key].append(psnr(image.mul(255).round().div(255), photo))
            power[key].append(
                frequency.statistics(image, photo)
                if moving or key == "fixed"
                else power["fixed"][-1]
            )
        results["noise"].append(psnr(clean, altered))
        results["diff"].append(float((clean - paired).square().mean().sqrt() * 255))
        gradients.append(gradient_profile(altered - clean, 8))
        phases.append(phase_profile(altered - clean, 8))
    profile = summarize(torch.cat(gradients), torch.cat(phases))
    shifted = drift(raw[:count], torch.cat(updated))
    means = {k: float(np.mean(v)) for k, v in results.items()}
    for key in power:
        band = frequency.ratios(torch.cat(power[key]).sum(0).numpy())[3]
        means[key + "_power"] = float(band[0])
        means[key + "_correlation"] = float(band[4])
    if name == START and not smoke:
        for key, other in (("fixed", "psnr"), ("noise", "noise_psnr"), ("fixed_power", "power")):
            np.testing.assert_allclose(means[key], original[other], rtol=2e-5)
    record = dict(
        name=name,
        minute=minute,
        weights=digest(weights(name, minute)),
        base=digest(weights(BASE)),
        rows=ROWS[:count],
        summary=means,
        drift=shifted,
        noise_boundary=profile["ratio"],
        noise_by_phase=profile["phases"],
        per_photo=results,
        seconds=time.monotonic() - started,
    )
    if not smoke:
        write_json(ROOT / "trajectory" / f"{name}_{minute}.json", record)
    print(
        name,
        minute,
        {key: round(v, 5) for key, v in means.items()},
        [round(shifted[k], 5) for k in ("rms", "raw_test", "affine_test", "linear_test")],
        round(profile["ratio"], 4),
        round(record["seconds"], 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(START, *TRIALS))
    parser.add_argument("minute", type=int, choices=(20, 40, 60))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    measure(args.name, args.minute, args.smoke)
