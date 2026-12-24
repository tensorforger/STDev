"""Initialize High from a matching translator or transfer a donor with paired training codes."""

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional

from stdev.paths import TRAINING_RUNS_DIRECTORY
from stdev.pipelines.taiga.alignment import ContextAlignment
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.direct import SPACES, LatentSpace
from stdev.pipelines.taiga.transport import Transport
from stdev.weights import weight_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from initialize import OUTPUT, TrainableBridge, TrainableFlow, calibrate, construct, write
from transport_v1 import initialize_flow

NETWORK = dict(readout="high", calls=4, noise=1.0, shift=1.25, correction=0.55)


def translator(source: str, variant: str) -> tuple[dict, str]:
    """Return the sampler, compatible predictor dimensions and donor file digest."""
    if variant == "base":
        path = weight_path(f"steppe_{source}_to_ay_base")
        network = dict(NETWORK)
    elif source == "flux" and variant == "quality":
        path = TRAINING_RUNS_DIRECTORY / "ayvae_flux_v1_quality" / "final.safetensors"
        with safe_open(path, framework="pt") as weights:
            config = json.loads(weights.metadata()["translator"])["config"]
        if (config["head_dim"], config["source_encoder_blocks"], config["condition_dim"]) != (
            64,
            2,
            512,
        ):
            raise ValueError("Unexpected FLUX.2 quality translator")
        network = dict(
            NETWORK,
            width=config["width"],
            hidden=config["mlp_hidden"],
            depth=config["depth"],
            context=config["source_encoder_width"],
        )
    else:
        raise ValueError("Use the FLUX.2 donor for the quality variant")
    with path.open("rb") as stream:
        return network, hashlib.file_digest(stream, "sha256").hexdigest()


def pack(values: Tensor, space: LatentSpace) -> Tensor:
    """Normalized [B,C,h,w] means to [B,C*f²,h/f,w/f] at stride 16, f = 16 / native stride."""
    if values.shape[1] != space.channels:
        raise ValueError((values.shape, space))
    return functional.pixel_unshuffle(values, 2) if space.stride == 8 else values


@torch.no_grad()
def context_fit(
    native: np.ndarray,
    space: LatentSpace,
    donor: np.ndarray,
    parent: Transport | Bridge,
    count: int,
    check: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, dict]:
    """Regress the donor's first context map on aligned training means.

    args:
        native: normalized [N,C,H/s,W/s] new encoder means
        donor: normalized [N,D,H/t,W/t] donor means from the identical training pictures
        parent: original decoder with stride t and D input channels
        count, check: disjoint training and diagnostic slice lengths
    returns:
        weight: [K,C*(16/s)²,3,3] FP32 on CPU
        bias: [K] FP32 on CPU
        report: fit digest, check-slice R² and RMS discrepancy
    """
    other = LatentSpace(parent.source, parent.align.in_channels, parent.stride)
    if native.ndim != 4 or donor.dtype.kind != "f" or native.dtype.kind != "f":
        raise ValueError("Expected two floating NCHW arrays")
    n, channels, h, w = native.shape
    size = (other.channels, h * space.stride // other.stride, w * space.stride // other.stride)
    if (
        channels != space.channels
        or donor.ndim != 4
        or donor.shape[1:] != size
        or min(count, check) < 1
        or min(n, len(donor)) < count + check
        or (h * space.stride) % 16
        or (w * space.stride) % 16
    ):
        raise ValueError((space, other, native.shape, donor.shape, count, check))
    tower = parent.context if isinstance(parent, Bridge) else parent.predictor.source_encoder
    reference = tower.input_conv
    estimator = ContextAlignment(
        space.channels * (16 // space.stride) ** 2, reference.out_channels, device
    )
    kernel, bias = reference.weight.float().to(device), reference.bias.float().to(device)
    digest = hashlib.sha256()
    errors = torch.zeros(3, dtype=torch.float64, device=device)

    def batches(start: int, end: int, training: bool) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield packed means [B,D,H/16,W/16] and aligned donor activations [N,K]."""
        for first in range(start, end, 8):
            last = min(end, first + 8)
            a, b = (np.ascontiguousarray(array[first:last]) for array in (native, donor))
            if training:
                digest.update(a)
                digest.update(b)
            codes = pack(torch.tensor(a, device=device, dtype=torch.float32), space)
            source = pack(torch.tensor(b, device=device, dtype=torch.float32), other)
            target = estimator.samples(source, kernel, bias)
            yield codes, target

    for codes, target in batches(0, count, True):
        estimator.add(codes, target)
    weight, offset, mean = estimator.solve()
    for codes, target in batches(count, count + check, False):
        prediction = estimator.samples(codes, weight, offset)
        errors[0] += (prediction - target).square().sum()
        errors[1] += (target - mean).square().sum()
        errors[2] += target.numel()
    if not torch.isfinite(errors).all() or errors[1] <= 0:
        raise ValueError("Invalid diagnostic data")
    result = dict(
        context_sha256=digest.hexdigest(),
        donor=other.name,
        context_rmse=float((errors[0] / errors[2]).sqrt()),
        context_r2=float(1 - errors[0] / errors[1]),
    )
    return weight.cpu(), offset.cpu(), result


@torch.no_grad()
def transplant(
    child: TrainableFlow | TrainableBridge,
    parent: Transport | Bridge,
    stats: dict[str, Tensor],
    weight: Tensor,
    bias: Tensor,
    skip: tuple[Tensor, Tensor] | None = None,
) -> None:
    """Keep the parent residual coordinates and import two new input convolutions.

    args:
        stats: new native-to-Ay linear alignment, in its own standardized units
        weight, bias: fitted [K,D,3,3] and [K] stride-16 context projection
        skip: optional [D,C,1,1] and [D] new-to-donor projection of native features
    """
    if (
        isinstance(child, Bridge) != isinstance(parent, Bridge)
        or child.native_skip != parent.native_skip
    ):
        raise ValueError("Keep the donor architecture and native skip setting")
    if parent.native_skip != (skip is not None) or (
        parent.native_skip and parent.readout != "medium"
    ):
        raise ValueError("Provide a native feature map only for the WiT skip")
    context = "context" if isinstance(child, Bridge) else "predictor.source_encoder"
    ratio = stats["scale"] / parent.scale
    offset = (stats["center"] - parent.center) / parent.scale
    phases = (child.stride // 8) ** 2
    scales = ratio.flatten().repeat_interleave(phases)
    shifts = offset.flatten().repeat_interleave(phases)
    state = dict(parent.state_dict())
    state.update(
        {
            "align.weight": stats["kernel"] * scales.view(-1, 1, 1, 1),
            "align.bias": stats["bias"] * scales + shifts,
            "std": stats["std"] * ratio,
            f"{context}.input_conv.weight": weight,
            f"{context}.input_conv.bias": bias,
        }
    )
    if skip is not None:
        projection, offset = skip
        channels = parent.align.in_channels
        if projection.shape != (channels, child.align.in_channels, 1, 1) or offset.shape != (
            channels,
        ):
            raise ValueError("Unexpected native projection shape")
        for name in ("rgb.0", "rgb.condition"):
            learned = state[name + ".weight"]
            if learned.shape[1:] != (32 + getattr(parent, "extra_channels", 0) + channels, 1, 1):
                raise ValueError("Expected two WiT input projections")
            existing = learned[:, -channels:, 0, 0].double()
            new = existing @ projection.flatten(1).double()
            state[name + ".weight"] = torch.cat(
                [learned[:, :-channels], new.float()[:, :, None, None]], dim=1
            )
            state[name + ".bias"] = (
                state[name + ".bias"].double() + existing @ offset.double()
            ).float()
    if not torch.isfinite(state["std"]).all() or (state["std"] <= 0).any():
        raise ValueError("Nonpositive residual scale")
    child.load_state_dict(state, strict=True)


def matched(name: str, seed: int, variant: str = "base") -> tuple[TrainableFlow, dict]:
    """Initialize the same translator and RGB weights as runs 0056, 0057 or 0059."""
    space = SPACES[name]
    network, digest = translator(name, variant)
    fit = dict(donor=name, matched=True, translator_sha256=digest)
    if variant != "base":
        fit["variant"] = variant
    description = dict(
        space=asdict(space),
        effort="high",
        seed=seed,
        network=network,
        fit=fit,
    )
    model = construct(description)
    if not isinstance(model, TrainableFlow):
        raise TypeError(type(model))
    initialize_flow(model, variant)
    return model, description


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--ay", type=Path)
    parser.add_argument("--donor-means", type=Path)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--donor", choices=tuple(SPACES))
    method.add_argument("--matched", action="store_true")
    parser.add_argument("--variant", choices=("base", "quality"), default="base")
    parser.add_argument("--name", required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--seed", type=int, default=18617)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Choose a source name using letters, digits and underscores")
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    source = args.name if args.matched else args.donor
    if args.variant == "quality" and source != "flux":
        parser.error("Quality weights are available for the FLUX.2 translator only")
    tag = "" if args.variant == "base" else args.variant + "_"
    paths = (args.native, args.ay, args.donor_means)
    if args.matched:
        if args.name not in SPACES or any(paths):
            parser.error("Use --matched with --name h3 or --name flux and no calibration arrays")
        model, info = matched(args.name, args.seed, args.variant)
        key = info["fit"]["translator_sha256"][:12]
        path = OUTPUT / f"taiga_{args.name}_high_{tag}matched_{key}.safetensors"
        write(model, path, info)
        print(path, flush=True)
        return
    if not all(paths):
        parser.error("Transfer requires --native, --ay and --donor-means")
    device = torch.device(args.device)
    native, raw, donor = (np.load(path, mmap_mode="r", allow_pickle=False) for path in paths)
    stats, info = calibrate(native, raw, args.count, args.check, device)
    space = LatentSpace(args.name, info["channels"], info["stride"])
    network, info["translator_sha256"] = translator(args.donor, args.variant)
    if args.variant != "base":
        info["variant"] = args.variant
    parent = Transport(args.donor, **network)
    initialize_flow(parent, args.variant)
    weight, bias, report = context_fit(native, space, donor, parent, args.count, args.check, device)
    info.update(report)
    print(json.dumps(info, sort_keys=True), flush=True)
    description = dict(
        space=asdict(space), effort="high", seed=args.seed, network=network, fit=info
    )
    child = construct(description)
    if not isinstance(child, TrainableFlow):
        raise TypeError(type(child))
    transplant(child, parent, stats, weight, bias)
    del parent
    fingerprint = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()[:12]
    path = OUTPUT / f"taiga_{space.name}_high_{tag}from_{args.donor}_{fingerprint}.safetensors"
    write(child, path, description)
    print(path, flush=True)


if __name__ == "__main__":
    main()
