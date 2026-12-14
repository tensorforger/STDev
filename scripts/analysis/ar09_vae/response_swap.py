"""Intervene on real decoded RGB from one exact 0133 DiT draw, keeping every latent fixed."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.benchmark.fid import FIDEvaluator, FIDReference
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import VALIDATION, write_json
from frozen_curve import ROOT as PRIOR
from frozen_curve import payload, read
from late_detail import energy
from metrics import FEATURES, STATS, Evaluator, boundary, kernel_average
from prepare import weights_digest
from response_controls import BASE, ROOT, START, TRIALS

CASES = (
    "teacher",
    "student",
    "teacher_detail",
    "teacher_coarse",
    "boost",
    "soften",
    "match_power",
    "local",
    "magnitude",
    "phase",
)
REGIONS = ("detail_center", "detail_border", "detail_shift")
PATH = ROOT / "swaps"


def shelf(device: str) -> Path:
    return PATH if device == "cuda" else ROOT / "swaps_cpu"


def folder(name: str) -> Path:
    return (
        PRIOR / "generation" / "05min" / name
        if name in (BASE, START)
        else ROOT / "generation" / name
    )


def samples(name: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Get rendered RGB bytes [3925,128,128,3], intended labels [3925], and run metadata."""
    source = folder(name)
    info = read(source / "metrics.json")
    assert info["parent"] == BASE and info["weights"] == weights_digest(name)
    images = torch.from_numpy(np.load(source / "samples.npy"))
    assert (
        images.shape == (3925, 128, 128, 3)
        and images.dtype == torch.uint8
        and payload(images) == info["rgb"]
    )
    labels = torch.load(source / "features.pt", map_location="cpu", weights_only=True)["labels"]
    return images, labels, info


def lowpass(image: torch.Tensor) -> torch.Tensor:
    """Apply a unit-sum binomial blur with reflected edges to [N,3,H,W] float RGB in byte units."""
    taps = image.new_tensor([1, 4, 6, 4, 1]) / 16
    kernel = torch.outer(taps, taps).view(1, 1, 5, 5).expand(3, 1, 5, 5).contiguous()
    return functional.conv2d(functional.pad(image, (2, 2, 2, 2), mode="reflect"), kernel, groups=3)


def paired_parts(ref: torch.Tensor, other: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Decompose equal [B,128,128,3] RGB byte pairs into [B,3,128,128] coarse and residual components."""
    images = torch.cat([ref, other]).permute(0, 3, 1, 2).float()
    coarse = lowpass(images)
    return (*coarse.chunk(2), *(images - coarse).chunk(2))


def interference(ref: torch.Tensor, other: torch.Tensor) -> dict:
    """Measure projection, coarse and detail error across paired RGB bytes [N,128,128,3]."""
    signals = []
    for a, b in zip(ref.split(32), other.split(32), strict=True):
        ca, cb, ra, rb = paired_parts(a, b)
        assert torch.equal((ca + ra).round().byte(), a.permute(0, 3, 1, 2))
        dc, dr = cb - ca, rb - ra
        signals.append(
            torch.stack(
                [
                    x.mean((1, 2, 3))
                    for x in (
                        ra.square(),
                        rb.square(),
                        ra * rb,
                        dc.square(),
                        dr.square(),
                        dc * dr,
                        (dc + dr).square(),
                    )
                ],
                1,
            )
        )
    a, b, c, d, e, f, g = torch.cat(signals).double().mean(0).tolist()
    np.testing.assert_allclose(d + e + 2 * f, g, rtol=1e-6)
    return dict(
        teacher_detail_rms=a**0.5,
        student_detail_rms=b**0.5,
        cosine=c / (a * b) ** 0.5,
        projection=c / a,
        gain=(a / b) ** 0.5,
        coarse_error=d**0.5,
        detail_error=e**0.5,
        cross=2 * f,
        full_error=g**0.5,
    )


def combine(
    ref: torch.Tensor, other: torch.Tensor, case: str, stats: dict, high_power: float
) -> torch.Tensor:
    """Return one clamped RGB [B,128,128,3] byte intervention on a pair of equally shaped inputs."""
    if case == "teacher":
        return ref
    if case == "student":
        return other
    ca, cb, ra, rb = paired_parts(ref, other)
    if case == "teacher_detail":
        y = cb + ra
    elif case == "teacher_coarse":
        y = ca + rb
    elif case in ("detail_center", "detail_border"):
        positions = torch.arange(128, device=ra.device)
        distance = torch.minimum(positions, 127 - positions)
        margin = torch.minimum(distance[:, None], distance[None, :])
        center = ((margin + 0.5 - 12) / 8).clamp(0, 1)
        weight = center if case == "detail_center" else 1 - center
        y = cb + rb + (ra - rb) * weight
    elif case == "detail_shift":
        y = cb + functional.pad(ra, (1, 0, 0, 0), mode="reflect")[..., :-1]
    elif case == "boost":
        y = cb + rb * stats["gain"]
    elif case == "soften":
        y = ca + ra / stats["gain"]
    elif case == "match_power":
        y = cb + rb * high_power
    elif case == "local":

        def contrast(residual: torch.Tensor) -> torch.Tensor:
            """Local RGB RMS over a 9×9 patch, [B,3,H,W] byte-scale residual to [B,1,H,W]."""
            return (
                1
                + functional.avg_pool2d(
                    residual.square().mean(1, keepdim=True), 9, 1, 4, count_include_pad=False
                )
            ).sqrt()

        y = cb + rb * contrast(ra) / contrast(rb)
    elif case in ("magnitude", "phase"):
        a, b = torch.fft.rfft2(ra), torch.fft.rfft2(rb)
        amplitude, angle = (a, b) if case == "magnitude" else (b, a)
        adjusted = angle * amplitude.abs() / angle.abs().clamp_min(1e-6)
        y = cb + torch.fft.irfft2(adjusted, s=rb.shape[-2:])
    else:
        raise ValueError(case)
    return y.round().clamp(0, 255).byte().permute(0, 2, 3, 1).contiguous()


class HostEvaluator(Evaluator):
    """Use the generation evaluator with the same real features and Inception weights on CPU."""

    def __init__(self) -> None:
        self.fid = FIDEvaluator(
            [
                FIDReference(
                    name="fid", image_dir=str(VALIDATION / "ground_truth"), stats_path=str(STATS)
                )
            ],
            image_size=128,
            device="cpu",
            batch_size=32,
            num_workers=0,
        )
        features = torch.load(FEATURES, map_location="cpu", mmap=True, weights_only=True)
        self.real = features["real"]
        self.real_self = kernel_average(self.real, self.real, True)
        self.centers = features["centers"]
        self.unit = features["train_unit"]
        self.parts = []
        self.hook = self.fid.metrics[None].inception.register_forward_hook(self.save_features)


@torch.no_grad()
def intervene(name: str, case: str, device: str, smoke: bool) -> None:
    started = time.monotonic()
    ref, classes, info = samples(BASE)
    other, labels, record = samples(name)
    assert torch.equal(labels, classes)
    for k in ("dit", "codes", "samples", "sampling_seed", "steps"):
        assert info[k] == record[k]
    if smoke:
        ref, other = ref[:32], other[:32]
    stats = interference(ref, other)
    ratio = np.sum(np.array(record["power"])[:, -1]) / np.sum(np.array(info["power"])[:, -1])
    factor = 1 / ratio**0.5
    output = shelf(device) / name / case
    output.mkdir(exist_ok=True, parents=True)
    metric = HostEvaluator() if device == "cpu" else Evaluator()
    images = []
    size = 64 if device == "cuda" else 32
    for a, b in zip(ref.split(size), other.split(size), strict=True):
        out = combine(a, b, case, stats, factor)
        metric.update(out.permute(0, 3, 1, 2).float().to(device) / 255)
        images.append(out)
    rgb = torch.cat(images)
    if smoke:
        assert len(metric.parts) == 1 and metric.parts[0].shape == (32, 2048)
        print(name, case, stats, payload(rgb), time.monotonic() - started)
        return
    result = metric.compute(classes.to(device), output / "features.pt")
    if case in ("teacher", "student"):
        target = info if case == "teacher" else record
        assert payload(rgb) == target["rgb"]
        result["difference_from_archived_gpu"] = {
            k: result[k] - target[k] for k in ("fid", "kid", "class_accuracy")
        }
        if device == "cuda":
            for key, tol in (("fid", 0.01), ("kid", 2e-5), ("class_accuracy", 0.0005)):
                assert abs(result[key] - target[key]) < tol, (key, result[key], target[key])
    power = energy(rgb)
    result.update(boundary(rgb))
    result.update(
        name=name,
        case=case,
        stats=stats,
        top_power_ratio=float(power[:, -1].sum() / np.sum(np.array(info["power"])[:, -1])),
        top_boost=factor,
        dit=info["dit"],
        codes=info["codes"],
        teacher=info["weights"],
        student=record["weights"],
        sha256=payload(rgb),
        seconds=time.monotonic() - started,
        device=device,
    )
    write_json(output / "metrics.json", result)
    print(
        name,
        case,
        round(result["fid"], 4),
        round(1000 * result["kid"], 3),
        round(100 * result["class_accuracy"], 3),
        round(result["top_power_ratio"], 3),
        round(result["seconds"], 1),
        flush=True,
    )


def report(name: str, device: str) -> None:
    from quick_report import paired_results

    results = {}
    for case in CASES:
        folder = shelf(device) / name / case
        item = read(folder / "metrics.json")
        assert item["student"] == weights_digest(name) and item["teacher"] == weights_digest(BASE)
        results[case] = dict(points=[item], features=folder / "features.pt")
        print(
            case,
            *(
                round(item[k], 5)
                for k in ("fid", "kid", "class_accuracy", "top_power_ratio", "boundary_vs_midpoint")
            ),
        )
    paired_results(results, "student", "swap", shelf(device) / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(START, *TRIALS))
    parser.add_argument("case", choices=(*CASES, *REGIONS, "report", "regions", "all", "extended"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.case == "report":
        report(args.name, args.device)
    elif args.case in ("all", "regions", "extended"):
        tests = {"all": CASES, "regions": REGIONS, "extended": (*CASES, *REGIONS)}
        for variant in tests[args.case]:
            intervene(args.name, variant, args.device, args.smoke)
    else:
        intervene(args.name, args.case, args.device, args.smoke)
