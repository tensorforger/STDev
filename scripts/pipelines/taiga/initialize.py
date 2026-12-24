"""Prepare trainable direct Taiga decoders from paired clean means in another latent space."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.ayvae.translator import align
from stdev.pipelines.taiga.alignment import LinearAlignment
from stdev.pipelines.taiga.direct import Direct, LatentSpace, ShortResidual

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from bridge_v4 import Corrected
from conditioned_v1 import fuse, teacher
from field_v1 import DEFAULTS
from supported_v1 import Supported, SupportedFlow, supported_crop
from swift_v1 import compose, preview

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "taiga" / "initializations"
FORMAT = "stdev.taiga.initialization.v1"


class Trainable(Direct):
    """Shared full-frame training context for the two calibrated architectures."""

    margin: int = 0
    origins: Tensor | None = None

    def render_crop(self, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Local/full [B,C,h,w] means and offsets [B,2] to signed RGB [B,3,s*h,s*w]."""
        return self.local(codes, self.context(frame))

    def forward(self, codes: Tensor, frame: Tensor | None = None) -> Tensor:
        """Normalized crop [B,C,h,w] and optional full native means [B,C,H,W] to signed RGB [B,3,sh,sw].

        The local mean must be a crop from the corresponding full mean aligned
        to 16-pixel image boundaries. Omit the frame for whole-image training.
        """
        if self.margin and frame is not None and codes.shape != frame.shape:
            if self.origins is None:
                raise ValueError("Extra crop support requires pixel origins")
            return supported_crop(
                self.render_crop, codes, frame, self.origins, self.stride, self.margin
            )
        return self.local(codes, self.context(codes if frame is None else frame))


class SampledCrop:
    """Use the captured batch's origins to crop the full spatial conditioning field."""

    margin: int = 0
    origins: Tensor | None = None

    def forward(self, codes: Tensor, frame: Tensor | None = None) -> Tensor:
        """Normalized [B,C,h,w] local and full means to signed, sampled RGB [B,3,s*h,s*w]."""
        if frame is None:
            frame = codes
        origins = self.origins
        if origins is None:
            if codes.shape != frame.shape:
                raise ValueError("The local flow path requires explicit pixel origins")
            origins = torch.zeros((len(codes), 2), dtype=torch.long, device=codes.device)
        return self.decode_crop(codes, frame, origins)


class TrainableFlow(SampledCrop, SupportedFlow):
    """Adapt a variable-time predictor and train its last velocity and RGB readout."""


class TrainableBridge(SampledCrop, Supported, Corrected):
    """Adapt a specialized one-call predictor and its RGB readout."""


Model = Trainable | TrainableFlow | TrainableBridge


def architecture(description: dict) -> str:
    """Distinguish direct, fixed-time and variable-time networks by their serialized configuration."""
    network = description["network"]
    effort = description["effort"]
    if "kind" in network and effort in ("low", "medium"):
        return "direct"
    readout = network.get("readout")
    if effort == "medium" and readout == "medium":
        return "transport" if "calls" in network else "bridge"
    if "calls" in network and readout == "high" and effort in ("medium", "high"):
        return "transport"
    raise ValueError(f"Inconsistent effort and network: {effort} {network}")


def construct(description: dict) -> Model:
    """Build the selected decoder with no dependency on the donor weights."""
    space = LatentSpace(**description["space"])
    kind = architecture(description)
    if kind == "transport":
        model = TrainableFlow(space, gradient_calls=1, **description["network"])
        model.align.requires_grad_(False)
        model.predictor.conditioning.hff_projection.requires_grad_(False)
        return model
    if kind == "bridge":
        return TrainableBridge(space, **description["network"])
    return Trainable(space, **description["network"])


def configuration(effort: str, compact: bool = False) -> dict:
    """Use the transferred architecture for each supported direct readout."""
    if effort == "medium":
        return dict(DEFAULTS)
    if effort == "low":
        return dict(
            kind="preview",
            kernel=5,
            native_depth=0 if compact else 2,
            depth=2 if compact else 3,
            mid_depth=0 if compact else 1,
            width=128,
            middle=64,
            fine=32,
        )
    raise ValueError(effort)


@torch.no_grad()
def initialize(
    space: LatentSpace, effort: str, stats: dict[str, Tensor], compact: bool = False
) -> Trainable:
    """Construct a trainable direct decoder on CPU from an encoder-pair fit.

    args:
        stats: outputs of LinearAlignment.solve(), with [32*(stride/8)²,C,3,3]
            kernels on normalized native means and raw Ay target statistics
    returns:
        decoder: accepts normalized native [B,C,H/s,W/s] means for H,W divisible by 16
            and returns unclamped FP32 unit-scale RGB [B,3,H,W] through its decode method
    """
    expected = (32 * (space.stride // 8) ** 2, space.channels, 3, 3)
    if stats["kernel"].shape != expected or stats["bias"].shape != (expected[0],):
        raise ValueError("Calibration and native layout disagree")
    if any(not t.isfinite().all() for t in stats.values()) or (stats["scale"] <= 0).any():
        raise ValueError("Invalid alignment values")
    stats = {key: t.cpu().float() for key, t in stats.items()}
    decoder = Trainable(space, **configuration(effort, compact))
    readout, alpha = teacher()
    if effort == "medium":
        fuse(decoder.stem[0], readout, stats, alpha)
        decoder.trunk.load_state_dict(readout[1].state_dict())
        for index in range(6):
            decoder.upsample[index].load_state_dict(readout[index + 2].state_dict())
        last = readout[8]
    else:
        small = preview()
        compose(decoder.stem[0], small, stats, alpha)
        decoder.trunk[1].load_state_dict(small[2].state_dict())
        decoder.upsample[0].load_state_dict(small[4].state_dict())
        decoder.upsample[3].load_state_dict(small[7].state_dict())
        last = small[10]
        for layer in decoder.modules():
            if isinstance(layer, ShortResidual):
                nn.init.zeros_(layer.branch[-1].weight)
                nn.init.zeros_(layer.branch[-1].bias)
        if decoder.native is not None:
            nn.init.zeros_(decoder.native[-2].weight)
            nn.init.zeros_(decoder.native[-2].bias)
    decoder.upsample[6].weight.copy_(last.weight[:12])
    decoder.upsample[6].bias.copy_(last.bias[:12])
    nn.init.zeros_(decoder.context.project[-1].weight)
    nn.init.zeros_(decoder.context.project[-1].bias)
    return decoder


def restore(path: Path) -> Model:
    """Load a training initialization into the original FP32 network, independent of the Ay decoder."""
    with safe_open(path, framework="pt") as snapshot:
        meta = snapshot.metadata()
    if meta.get("format") != FORMAT:
        raise ValueError("Expected a Taiga initialization")
    description = json.loads(meta["description"])
    model = construct(description)
    model.load_state_dict(load_file(path), strict=True)
    return model


@torch.no_grad()
def calibrate(
    native: np.ndarray, raw: np.ndarray, count: int, check: int, device: torch.device
) -> tuple[dict[str, Tensor], dict]:
    """Fit a streaming native-to-Ay map and check it on the next disjoint array rows.

    args:
        native: [N,C,h,w] normalized floating means from a frozen image encoder
        raw: [N,32,h*f,w*f] raw Ay RGB means of the identical training images, f=1 or 2
        count: number of paired training images to fit
        check: subsequent pairs reserved for validation
    returns:
        statistics: LinearAlignment parameters in CPU FP32
        description: calibration slice digests, raw Ay RMSE and inferred geometry
    """
    if native.ndim != 4 or raw.ndim != 4 or native.dtype.kind != "f" or raw.dtype.kind != "f":
        raise ValueError("Use two floating-point NCHW arrays")
    images, channels, height, width = native.shape
    if min(native.shape) < 1 or min(count, check) < 1 or count + check > images:
        raise ValueError("Insufficient paired rows")
    factor = raw.shape[2] // height
    if factor not in (1, 2) or raw.shape != (images, 32, height * factor, width * factor):
        raise ValueError("Expected 8× or 16× native stride and matching NCHW Ay means")
    if any(value * factor % 2 for value in (height, width)):
        raise ValueError("Use RGB dimensions divisible by 16")
    digest = hashlib.sha256()
    estimator = LinearAlignment(channels, factor, device)
    statistics: dict[str, Tensor] = {}
    error = 0.0
    for start, end, training in ((0, count, True), (count, count + check, False)):
        for first in range(start, end, 4):
            last = min(end, first + 4)
            a, b = (np.ascontiguousarray(array[first:last]) for array in (native, raw))
            if training:
                for array in (a, b):
                    digest.update(array)
            codes = torch.tensor(a, device=device, dtype=torch.float32)
            target = torch.tensor(b, device=device, dtype=torch.float32)
            if training:
                estimator.add(codes, target)
            else:
                estimate = align(codes, statistics) * statistics["scale"] + statistics["center"]
                error += (estimate - target).square().mean().item() * (last - first)
        if training:
            statistics = estimator.solve()
    if not np.isfinite(error):
        raise ValueError("Invalid diagnostic sample")
    info = dict(
        channels=channels,
        stride=8 * factor,
        fit_count=count,
        check_count=check,
        fit_sha256=digest.hexdigest(),
        raw_ay_rmse=(error / check) ** 0.5,
    )
    return {key: t.cpu() for key, t in statistics.items()}, info


def write(model: Model, path: Path, description: dict) -> None:
    """Keep the initialization separate from trained deployment packages."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    save_file(
        {key: tensor.contiguous() for key, tensor in model.state_dict().items()},
        temp,
        metadata={
            "format": FORMAT,
            "description": json.dumps(description, sort_keys=True, allow_nan=False),
        },
    )
    loaded = restore(temp)
    for key, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, loaded.state_dict()[key], rtol=0, atol=0)
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", required=True, type=Path, help="Normalized native training means in .npy format"
    )
    parser.add_argument(
        "--ay",
        required=True,
        type=Path,
        help="Corresponding unnormalized Ay RGB means in .npy format",
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--seed", type=int, default=5785)
    parser.add_argument(
        "--compact-low",
        action="store_true",
        help="Use only two preview residual blocks as in AR12 runs 0060/61",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--efforts", nargs="+", choices=("low", "medium"), default=["low", "medium"]
    )
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Use letters, numbers and underscores in the source name")
    torch.set_num_threads(6)
    native, raw = (
        np.load(path, mmap_mode="r", allow_pickle=False) for path in (args.native, args.ay)
    )
    stats, info = calibrate(native, raw, args.count, args.check, torch.device(args.device))
    space = LatentSpace(args.name, info["channels"], info["stride"])
    print(json.dumps(info, sort_keys=True), flush=True)
    for effort in args.efforts:
        torch.manual_seed(args.seed)
        model = initialize(space, effort, stats, compact=args.compact_low)
        description = dict(
            space=asdict(space),
            effort=effort,
            seed=args.seed,
            network=configuration(effort, compact=args.compact_low),
            fit=info,
        )
        tag = "low_compact" if effort == "low" and args.compact_low else effort
        path = OUTPUT / f"taiga_{args.name}_{tag}_{info['fit_sha256'][:12]}_{args.seed}.safetensors"
        write(model, path, description)
        print(path, flush=True)


if __name__ == "__main__":
    main()
