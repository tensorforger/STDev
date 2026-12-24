"""Reuse a deployed Taiga flow or direct decoder using only paired clean native means from two encoders."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.pipelines.ayvae.translator import align
from stdev.pipelines.taiga.alignment import ContextAlignment, LinearAlignment
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.direct import Direct, LatentSpace
from stdev.pipelines.taiga.transport import Transport
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from direct_transfer import batches, errors, fit_direct, select
from frame_fit import fit_frame_affine
from initialize import OUTPUT, Trainable, TrainableBridge, TrainableFlow, construct, write
from initialize_high import context_fit, transplant


@torch.no_grad()
def baseline_fit(
    native: np.ndarray,
    space: LatentSpace,
    donor: np.ndarray,
    parent: Transport | Bridge,
    count: int,
    check: int,
    device: torch.device,
) -> tuple[dict[str, Tensor], dict]:
    """Fit the donor's linear baseline while retaining its residual sampler units.

    args:
        native: [N,C,H/s,W/s] normalized means at the new stride s
        donor: [N,D,H/t,W/t] normalized donor means at stride t from the same RGB
        parent: pretrained flow with a stride-eight baseline
        count, check: lengths of disjoint training and diagnostic slices
    returns:
        statistics: CPU FP32 alignment parameters in the donor's baseline coordinates
        report: diagnostic errors on the next check images, before RGB training
    """
    factor = space.stride // 8
    if native.ndim != 4 or donor.ndim != 4 or min(count, check) < 1:
        raise ValueError("Use two NCHW arrays with nonempty training and diagnostic slices")
    height, width = (size * space.stride for size in native.shape[-2:])
    expected = (parent.align.in_channels, height // parent.stride, width // parent.stride)
    if (
        native.dtype.kind != "f"
        or donor.dtype.kind != "f"
        or min(len(native), len(donor)) < count + check
        or min(height, width) < 16
        or height % 16
        or width % 16
        or donor.shape[1:] != expected
        or native.shape[1] != space.channels
    ):
        raise ValueError((native.shape, donor.shape, expected))
    kernel = parent.align.weight.float().to(device)
    bias = parent.align.bias.float().to(device)
    center = parent.center.float().to(device)
    scale = parent.scale.float().to(device)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid donor scale")
    estimator = LinearAlignment(space.channels, factor, device)
    digest = hashlib.sha256()
    errors = torch.zeros(3, dtype=torch.float64, device=device)
    stats = {}
    for begin, end, fit in ((0, count, True), (count, count + check, False)):
        for first in range(begin, end, 4):
            last = min(end, first + 4)
            pair = [np.ascontiguousarray(items[first:last]) for items in (native, donor)]
            if fit:
                for array in pair:
                    digest.update(array)
            x, y = (torch.tensor(values, device=device, dtype=torch.float32) for values in pair)
            raw = functional.conv2d(y, kernel, bias, padding=1)
            target = functional.pixel_shuffle(raw, parent.stride // 8) * scale + center
            if fit:
                estimator.add(x, target)
            else:
                prediction = align(x, stats) * stats["scale"] + stats["center"]
                errors[0] += ((prediction - target) / scale).square().sum(dtype=torch.float64)
                errors[1] += ((target - stats["center"]) / scale).square().sum(dtype=torch.float64)
                errors[2] += target.numel()
        if fit:
            stats = estimator.solve()
    if not torch.isfinite(errors).all() or errors[1] <= 0:
        raise ValueError("Invalid baseline targets")
    stats["std"] = parent.std.float().to(device) * scale / stats["scale"]
    report = dict(
        channels=space.channels,
        stride=space.stride,
        fit_count=count,
        check_count=check,
        fit_sha256=digest.hexdigest(),
        baseline_rmse=float((errors[0] / errors[2]).sqrt()),
        baseline_r2=float(1 - errors[0] / errors[1]),
    )
    return {name: value.cpu() for name, value in stats.items()}, report


def finer(codes: Tensor, stride: int) -> Tensor:
    """Map normalized [B,C,H/s,W/s] means at stride s to raw WiT inputs [B,C,H/8,W/8]."""
    return functional.interpolate(codes, scale_factor=2, mode="nearest") if stride == 16 else codes


@torch.no_grad()
def native_fit(
    native: np.ndarray,
    space: LatentSpace,
    donor: np.ndarray,
    parent: Transport | Bridge,
    count: int,
    check: int,
    device: torch.device,
) -> tuple[tuple[Tensor, Tensor], dict]:
    """Regress the donor's last WiT input channels on the new native features.

    args:
        native, donor: paired normalized [N,C,H/s,W/s] and [N,D,H/t,W/t] arrays
    returns:
        projection: FP32 [D,C,1,1] and [D] on CPU to fold into the WiT inputs
        report: full-grid error on a disjoint training slice
    """
    estimator = ContextAlignment(space.channels, parent.align.in_channels, device, 1)
    for x, y in batches(native, donor, 0, count, device):
        estimator.add(finer(x, space.stride), select(finer(y, parent.stride), 3), 3)
    kernel, offset, average = estimator.solve()
    error = torch.zeros(3, dtype=torch.float64, device=device)
    for x, y in batches(native, donor, count, count + check, device):
        prediction = functional.conv2d(finer(x, space.stride), kernel, offset)
        error += errors(prediction, finer(y, parent.stride), average)
    if not torch.isfinite(error).all() or (error[1:] <= 0).any():
        raise ValueError("Invalid native-skip fit")
    report = dict(
        native_r2=float(1 - error[0] / error[1]), native_rmse=float((error[0] / error[2]).sqrt())
    )
    return (kernel.cpu(), offset.cpu()), report


def transfer(
    package: Path,
    native: np.ndarray,
    name: str,
    donor: np.ndarray,
    count: int,
    check: int,
    seed: int,
    device: torch.device,
    stem_kernel: int | None = None,
    match_features: bool = False,
    frame_affine: bool = False,
) -> tuple[TrainableFlow | TrainableBridge | Trainable, dict]:
    """Prepare an RGB adaptation from aligned [N,C,H/s,W/s] and [N,D,H/t,W/t] mean arrays."""
    if not name.replace("_", "").isalnum() or native.ndim != 4 or donor.ndim != 4:
        raise ValueError("Supply NCHW arrays and a simple source name")
    torch.manual_seed(seed)
    decoder = TaigaDecoder(package, device="cpu", dtype=torch.float32)
    parent = decoder.model
    if not isinstance(parent, Direct) and (
        not isinstance(parent, (Transport, Bridge))
        or (parent.native_skip and parent.readout != "medium")
    ):
        raise ValueError("Use a direct decoder, a WiT readout or a flow without a native skip")
    if not native.shape[2]:
        raise ValueError(native.shape)
    stride = donor.shape[2] * parent.stride // native.shape[2]
    space = LatentSpace(name, native.shape[1], stride)
    spec = decoder.metadata
    network = dict(spec["network"])
    if isinstance(parent, Bridge) and parent.frame_affine is not None:
        raise ValueError("Use a decoder without an existing frame correction as the donor")
    if frame_affine and not isinstance(parent, Bridge):
        raise ValueError("Use a fixed-time decoder for frame correction")
    if match_features and not isinstance(parent, Direct):
        raise ValueError("Use feature matching with a Low preview")
    if stem_kernel is not None:
        if not isinstance(parent, Direct) or parent.kind != "preview":
            raise ValueError("Choose a stem kernel only when transferring a Low preview")
        network["kernel"] = stem_kernel
    info = dict(space=asdict(space), effort=spec["effort"], network=network, seed=seed)
    child = construct(info)
    if isinstance(parent, Direct) and isinstance(child, Trainable):
        report = fit_direct(child, parent, native, donor, count, check, device, match_features)
    elif isinstance(parent, (Transport, Bridge)) and isinstance(
        child, (TrainableFlow, TrainableBridge)
    ):
        stats, report = baseline_fit(native, space, donor, parent, count, check, device)
        weight, bias, context = context_fit(native, space, donor, parent, count, check, device)
        report.update(context)
        skip = None
        if parent.native_skip:
            skip, measurement = native_fit(native, space, donor, parent, count, check, device)
            report.update(measurement)
        transplant(child, parent, stats, weight, bias, skip=skip)
        if frame_affine:
            report.update(fit_frame_affine(child, parent, native, donor, count))
            network["frame_affine"] = True
        torch.testing.assert_close(child.std, parent.std, rtol=2e-6, atol=1e-7)
    else:
        raise TypeError((type(child), type(parent)))
    with package.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report.update(decoder_sha256=digest, donor_run=spec["run"], donor_steps=spec["steps"])
    info["fit"] = report
    return child, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--donor-means", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--seed", type=int, default=18617)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--stem-kernel", type=int, choices=(3, 5), help="New native kernel size for a Low preview"
    )
    parser.add_argument(
        "--match-features",
        action="store_true",
        help="Fit the Low frame descriptor to post-affine features",
    )
    parser.add_argument(
        "--frame-affine",
        action="store_true",
        help="Predict per-channel gain and bias of a one-call donor's base",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    native, donor = (
        np.load(path, mmap_mode="r", allow_pickle=False) for path in (args.native, args.donor_means)
    )
    model, info = transfer(
        args.package,
        native,
        args.name,
        donor,
        args.count,
        args.check,
        args.seed,
        torch.device(args.device),
        args.stem_kernel,
        args.match_features,
        args.frame_affine,
    )
    print(json.dumps(info, sort_keys=True, allow_nan=False), flush=True)
    identity = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    path = OUTPUT / f"taiga_{args.name}_{info['effort']}_decoder_{identity}.safetensors"
    write(model, path, info)
    print(path, flush=True)


if __name__ == "__main__":
    main()
