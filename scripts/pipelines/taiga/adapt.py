"""Run the Taiga recipe on screened, aligned RGB and clean native-mean arrays."""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.pipelines.taiga.depth import open_medium
from stdev.pipelines.taiga.direct import LatentSpace
from stdev.pipelines.taiga.recipe import incompatibility

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from bounded_v1 import bounded
from bridge_v2 import initialize as expand_bridge
from distribution_v1 import MEASUREMENTS, DistributionUpdate
from initialize import FORMAT, Model, TrainableBridge, TrainableFlow, architecture, construct
from interface import Plan
from latent_v1 import TAGS as VELOCITY_METRICS
from latent_v1 import FlowUpdate, LatentBatch, LatentStage
from multiscale_v1 import FrameBatch, Geometry, Group, Mixture, Stage, crop_spatial, weights
from multitrain_v1 import train
from ranking_v1 import RankingUpdate
from token_v1 import TokenUpdate
from transport_v3 import initialize as expand_readout
from transport_v6 import initialize as expand_predictor

RECIPE = "stdev.taiga.adaptation.v1"


def description(path: Path) -> dict:
    """Accept Taiga initializations and FP32 checkpoints produced by this adaptation loop."""
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata() or {}
    if metadata.get("format") == FORMAT:
        return json.loads(metadata["description"])
    plan = json.loads(metadata.get("taiga.plan", "{}"))
    if plan.get("format") != RECIPE:
        raise ValueError("Expected a Taiga initialization or adaptation")
    return {k: plan[k] for k in ("space", "effort", "network", "fit")}


def restore(path: Path) -> Model:
    """Load an adaptation in native normalized coordinates, ready for training or inference."""
    info = description(path)
    model = construct(info)
    model.load_state_dict(load_file(path), strict=True)
    return model


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Adaptation:
    """One timed adaptation or continuation, with the original space and calibration provenance."""

    name: str
    space: LatentSpace
    effort: str
    network: dict
    fit: dict
    initial: str
    initial_sha256: str
    manifest: str
    manifest_sha256: str
    options: dict
    seconds: int
    rate: float
    warmup: int
    seed: int
    gram: float = 0.6
    perceptual: float = 0.25
    format: str = RECIPE

    @property
    def source(self) -> str:
        return self.space.name

    def output(self, smoke: bool = False) -> Path:
        root = DEV_DIRECTORY if smoke else RESEARCH_OUTPUTS_DIRECTORY
        return root / "taiga_adapt" / self.name

    def build(self) -> Model:
        path = REPOSITORY_ROOT / self.initial
        if digest(path) != self.initial_sha256:
            raise ValueError("The initial weights changed")
        parent = description(path)
        model = construct(parent | dict(network=self.network, effort=self.effort))
        state = load_file(path)
        if self.options.get("double_width"):
            expand_predictor(model, state, self)
        elif isinstance(model, TrainableBridge):
            expand_bridge(model, state, self)
        elif self.network.get("native_skip") and not parent["network"].get("native_skip"):
            if model.readout == "medium":
                model.load_state_dict(open_medium(model, state), strict=True)
            else:
                expand_readout(model, state, self)
        else:
            model.load_state_dict(state, strict=True)
        model.margin = self.options.get("margin", 0)
        if isinstance(model, TrainableFlow):
            model.gradient_calls = self.options.get("gradient_calls", 1)
            model.align.requires_grad_(self.options.get("train_alignment", False))
        if self.options.get("velocity"):
            if not isinstance(model, TrainableFlow):
                raise ValueError("Velocity training requires a High flow")
            model.rgb.requires_grad_(False)
        return model


def training_file(value: str) -> Path:
    """Keep the training namespace, allow storage aliases and reject benchmark destinations."""
    root = TRAINING_DATA_DIRECTORY
    path = Path(os.path.abspath(root / value))
    if not path.is_relative_to(root) or path.suffix != ".npy":
        raise ValueError(f"Expected a .npy training array under {root}")
    target = path.resolve(strict=True)
    if any(
        target.is_relative_to(key.resolve())
        for key in (BENCHMARK_DATA_DIRECTORY, BENCHMARK_CACHE_DIRECTORY)
    ):
        raise ValueError(f"Cannot train on benchmark inputs at {target}")
    return path


def buckets(plan: Adaptation) -> tuple[dict[Geometry, list[Group]], dict[Geometry, list[float]]]:
    """Validate the full-frame shapes and group compatible crops without resampling any latents."""
    path = REPOSITORY_ROOT / plan.manifest
    if digest(path) != plan.manifest_sha256:
        raise ValueError("Training manifest changed")
    manifest = json.loads(path.read_text())
    mix = manifest["mix"]
    if not mix or not all(np.isfinite(p) and p > 0 for p in mix.values()):
        raise ValueError("Use positive source probabilities")
    areas = defaultdict(list)
    limit = plan.options["maximum_pixels"]
    stride = plan.space.stride
    velocity = plan.options.get("velocity", False)
    for shard in manifest["shards"]:
        field = "ay" if velocity else "rgb"
        if field not in shard:
            raise ValueError(f"Missing {field} labels in {shard['native']}")
        pixels, native = (training_file(shard[key]) for key in (field, "native"))
        labels, means = (
            np.load(file, mmap_mode="r", allow_pickle=False) for file in (pixels, native)
        )
        if labels.ndim != 4 or means.dtype.kind != "f":
            raise ValueError("Expected 4D labels and floating native means")
        if velocity:
            if labels.shape[1] != 32 or labels.dtype.kind != "f":
                raise ValueError("Expected raw floating NCHW Ay RGB means")
            count, _, h, w = labels.shape
            height, width = h * 8, w * 8
        else:
            if labels.shape[3] != 3 or labels.dtype != np.uint8:
                raise ValueError("Expected uint8 NHWC RGB")
            count, height, width, _ = labels.shape
        expected = (count, plan.space.channels, height // stride, width // stride)
        if (
            means.ndim != 4
            or means.shape[1:] != expected[1:]
            or height % 16
            or width % 16
            or min(height, width) < 256
        ):
            raise ValueError((native, means.shape, expected))
        if len(means) != count and "rows" not in shard:
            raise ValueError("Partially encoded shards need explicit row indices")
        rows = shard.get("rows", list(range(count)))
        if (
            not rows
            or any(type(i) is not int or i < 0 or i >= min(count, len(means)) for i in rows)
            or len(set(rows)) != len(rows)
        ):
            raise ValueError("Supply distinct valid training rows")
        h, w = shard.get("crop", [height, width])
        if min(h, w) < 256 or h > height or w > width:
            raise ValueError("Invalid aligned crop")
        batch_limit = shard.get("batch", limit // 256**2)
        if type(batch_limit) is not int or batch_limit < 1:
            raise ValueError("A per-shard batch limit must be a positive integer")
        geometry = bounded(
            Geometry(height, width, h, w, batch_limit),
            limit,
            plan.options.get("crop_alignment", 64 if velocity else 256),
        )
        if plan.options.get("margin") and (height % 64 or width % 64):
            raise ValueError("Extra crop support requires frame dimensions divisible by 64")
        areas[geometry].append(Group(shard["source"], pixels, native, rows))
    if set(mix) != {group.source for groups in areas.values() for group in groups}:
        raise ValueError("Weights must cover every source exactly")
    return areas, weights(areas, mix)


class NativeStage(Stage):
    """Use explicit native stride for pinned frame buffers, including unfamiliar channel counts."""

    def __init__(
        self, plan: Adaptation, size: Geometry, shards: list[Group], chances: list[float], seed: int
    ) -> None:
        self.space = plan.space
        super().__init__(plan, size, shards, chances, seed)

    def allocate(self) -> FrameBatch:
        """Allocate RGB bytes, clean normalized FP16 means and 64-pixel aligned origins."""
        self.channels, self.stride = self.space.channels, self.space.stride
        return super().allocate()


class NativeTargets(NativeStage):
    """Fetch raw Ay labels through explicit manifest paths with the same prefetching as RGB."""

    def allocate(self) -> LatentBatch:
        """Allocate pinned NCHW targets, full means and aligned origins for the flow objective."""
        self.channels, self.stride = self.space.channels, self.space.stride
        return LatentStage.allocate(self)

    def fill(self, index: int, wait: bool) -> list[str]:
        if wait:
            self.events[index].synchronize()
        size = self.size
        targets, frames, origins = (value.numpy() for value in self.buffers[index])
        selected = np.searchsorted(self.chances, self.rng.random(size.batch))
        offsets = (
            (size.height - size.crop_height) // self.alignment + 1,
            (size.width - size.crop_width) // self.alignment + 1,
        )
        origins[:] = self.rng.integers(offsets, size=(size.batch, 2)) * self.alignment
        sources = []
        for i, choice in enumerate(selected):
            group = self.shards[choice]
            row = group.rows[self.rng.integers(len(group.rows))]
            y, x = origins[i] // 8
            targets[i] = self.mapped(group.pixels)[
                row, :, y : y + size.crop_height // 8, x : x + size.crop_width // 8
            ]
            frames[i] = self.mapped(group.latents)[row]
            sources.append(group.source)
        return sources

    def load(self, destination: LatentBatch | None = None) -> LatentBatch:
        """Transfer a full training batch at fixed CUDA addresses in LatentBatch layout."""
        return LatentBatch(*super().load(destination))


class NativeMixture(Mixture):
    """Keep configured source probabilities per update and sample uniformly within each source."""

    def __init__(self, plan: Adaptation) -> None:
        areas, probabilities = buckets(plan)
        self.sizes = list(areas)
        self.thresholds = np.cumsum([sum(probabilities[size]) for size in self.sizes])
        self.thresholds[-1] = 1
        self.rng = np.random.default_rng(plan.seed + 100)
        stage = NativeTargets if plan.options.get("velocity") else NativeStage
        self.stages = [
            stage(plan, size, areas[size], probabilities[size], plan.seed + i)
            for i, size in enumerate(self.sizes)
        ]
        self.steps = np.zeros(len(self.sizes), dtype=np.int64)


def local_batch(batch: FrameBatch, stride: int) -> tuple[Tensor, Tensor, Tensor]:
    """FrameBatch with complete means to RGB [B,H,W,3], local [B,C,H/s,W/s] and full [B,C,h,w]."""
    pixels, full, origins = batch
    local = crop_spatial(
        full, origins, pixels.shape[1] // stride, pixels.shape[2] // stride, stride
    )
    return pixels, local, full


class NativeUpdate(DistributionUpdate):
    """Use the same graph-captured optimizer as the paired phase with explicit phase geometry."""

    def __init__(self, plan: Adaptation) -> None:
        super().__init__(plan)
        self.objective.period = plan.space.stride
        if plan.options.get("image_phase"):
            from image_phase_v1 import PerImage

            self.objective = PerImage(self.objective)

    def step(self, batch: FrameBatch) -> Tensor:
        """Matched RGB/full-code batch to the ten detached training measurements."""
        local = local_batch(batch, self.model.stride)
        self.model.origins = batch.origins
        try:
            return super().step(local)
        finally:
            self.model.origins = None


class NativeTokenUpdate(NativeUpdate, TokenUpdate):
    """Add a token critic to the same native frame loader and phase geometry."""


class NativeRankingUpdate(NativeUpdate, RankingUpdate):
    """Compare matched token maps, with optional independent moment matching."""


def rgb_update(plan: Adaptation) -> type[NativeUpdate]:
    """Select the RGB objective without changing data loading or the native phase period."""
    if not plan.options.get("token_ratio"):
        return NativeUpdate
    if plan.options.get("ranking") or not plan.options["distribution"]:
        return NativeRankingUpdate
    return NativeTokenUpdate


def relative(path: Path) -> str:
    path = path.resolve(strict=True)
    root = REPOSITORY_ROOT.resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def recipe(number: int) -> Plan:
    """Load a supported training schedule without importing donor weights or data."""
    if not 0 <= number <= 9999:
        raise ValueError("Choose a Taiga run number between 0000 and 9999")
    path = RESEARCH_DIRECTORY / "ar12_taiga" / "runs" / f"run_{number:04d}.py"
    if not path.is_file():
        raise ValueError(f"No Taiga trial {number:04d}")
    plan = load_run(path).plan
    problem = incompatibility(plan.trainer, plan.perceptual, plan.gram, plan.options)
    if problem:
        raise ValueError(f"{problem} on {number:04d}")
    return plan


def recipe_defaults(plan: Plan) -> dict:
    """Transfer optimizer, loss and sampler settings while retaining the new layout."""
    settings = plan.options
    common = dict(
        seconds=plan.seconds,
        rate=plan.rate,
        warmup=plan.warmup,
        seed=plan.seed,
        maximum_pixels=settings["maximum_pixels"],
        hold=settings.get("hold", 0.5),
        crop_alignment=settings.get("crop_alignment", 64),
    )
    if plan.trainer == "latent_v1":
        return dict(**common, velocity=True)
    if "save_interval" in settings:
        common["save_minutes"] = settings["save_interval"] // 60
    return dict(
        **common,
        critic_start=settings.get("critic_start", 0.05),
        critic_ramp=settings.get("ramp", 0.1),
        pixel=settings.get("pixel", 1.0),
        phase=settings.get("phase", 0.0),
        image_phase=settings.get("image_phase", False),
        distribution=settings.get("distribution", 0.0),
        moment_decay=settings.get("moment_decay", 0.97),
        group_width=settings.get("group_width", 64),
        paired_dino=settings.get("dino", 0.0),
        token_ratio=settings.get("token_ratio", 0.0),
        ranking=settings.get("ranking", 0.0),
        jitter=settings.get("jitter", 16),
        margin=settings.get("margin", 0),
        gradient_calls=settings.get("gradient_calls"),
        train_alignment=settings.get("train_alignment", False),
        **{
            name: plan.network[name]
            for name in ("calls", "shift", "correction")
            if name in plan.network
        },
    )


def make_plan(args: argparse.Namespace) -> Adaptation:
    info = description(args.initial)
    kind = architecture(info)
    flow = kind == "transport"
    effort = getattr(args, "effort", None) or info["effort"]
    if effort != info["effort"]:
        if not flow or info["network"]["readout"] != "high":
            raise ValueError("Changing effort requires a flow with an Ay High renderer")
        architecture(info | dict(effort=effort))
    high = effort == "high"
    velocity = getattr(args, "velocity", False)
    origin = getattr(args, "recipe_run", None)
    if origin is not None:
        template = recipe(origin)
        if velocity != (template.trainer == "latent_v1"):
            raise ValueError("The supervision stage must match the chosen recipe")
        expected = (
            "transport"
            if "calls" in template.network
            else "bridge"
            if "noise" in template.network
            else "direct"
        )
        if kind != expected:
            raise ValueError(
                f"Run {origin:04d} expects a {expected} initialization, received {kind}"
            )
    pixel = getattr(args, "pixel", None)
    if pixel is not None and (velocity or not np.isfinite(pixel) or pixel < 0):
        raise ValueError("Use a finite, nonnegative pixel weight for RGB training")
    crop_alignment = getattr(args, "crop_alignment", None) or (64 if velocity else 256)
    if velocity and not high:
        raise ValueError("Use a High initialization with --velocity")
    image_phase = getattr(args, "image_phase", False)
    if image_phase and (velocity or args.phase <= 0):
        raise ValueError("Use image phase averaging with a positive RGB phase penalty")
    margin = getattr(args, "margin", 0)
    token_ratio = getattr(args, "token_ratio", 0.0)
    ranking = getattr(args, "ranking", 0.0)
    native_skip = getattr(args, "native_skip", False)
    calls = getattr(args, "calls", None)
    gradient_calls = getattr(args, "gradient_calls", None)
    train_alignment = getattr(args, "train_alignment", False)
    if train_alignment and (velocity or not flow):
        raise ValueError("Train the 3×3 base only during variable-time RGB adaptation")
    extra = getattr(args, "extra_channels", 0)
    double_width = getattr(args, "double_width", False)
    schedule = {
        key: getattr(args, key)
        for key in ("shift", "correction")
        if getattr(args, key, None) is not None
    }
    decay = getattr(args, "moment_decay", 0.97)
    paired = getattr(args, "paired_dino", 0.0)
    if not 0 <= decay < 1 or not np.isfinite(paired) or paired < 0:
        raise ValueError("Use a valid moment decay and nonnegative DINOv2 cosine weight")
    if margin < 0 or margin % 64:
        raise ValueError("Use a nonnegative multiple of 64 for the margin")
    if not 0 <= token_ratio <= 2:
        raise ValueError("Use a token critic ratio in [0,2]")
    if not 0 <= ranking <= 1 or (ranking and not token_ratio):
        raise ValueError("Use a ranking fraction in [0,1] with a positive token critic ratio")
    if velocity and (
        token_ratio or margin or native_skip or calls is not None or schedule or paired
    ):
        raise ValueError("Choose crop support, call count, extra critic or skip at the RGB stage")
    if native_skip and not (flow or kind == "bridge"):
        raise ValueError("The native readout skip requires a flow or one-call decoder")
    if (calls is not None or schedule) and not flow:
        raise ValueError("Use a variable-time flow to change the sampling schedule")
    if extra < 0 or extra and kind != "bridge":
        raise ValueError("Use nonnegative extra channels on a fixed-time Medium")
    if not all(np.isfinite(v) for v in schedule.values()) or schedule.get("shift", 1) <= 0:
        raise ValueError("Use finite sampling coefficients with a positive shift")
    network = dict(info["network"])
    network.update(schedule)
    if double_width:
        if not flow:
            raise ValueError("Double the width of a variable-time predictor")
        if native_skip and not network.get("native_skip"):
            raise ValueError("Widen the predictor and add new native features in separate stages")
        network["width"] = 2 * network.get("width", 576)
        network["hidden"] = 2 * network.get("hidden", 2304)
    if (
        kind == "bridge"
        and (native_skip or extra)
        and (network.get("native_skip") or network.get("extra_channels"))
    ):
        raise ValueError(
            "Expand the 32-channel readout once, then omit expansion flags when resuming"
        )
    if extra:
        network["extra_channels"] = extra
    if calls is not None:
        if calls < 1:
            raise ValueError("Choose at least one call")
        network["calls"] = calls
    if gradient_calls is not None:
        if velocity or not flow or not 1 <= gradient_calls <= network["calls"]:
            raise ValueError("Keep gradients through one to all sampler calls during RGB training")
    if native_skip:
        network["native_skip"] = True
    maximum_pixels = args.maximum_pixels
    if maximum_pixels is None:
        maximum_pixels = 524288 if flow and not velocity else 1024**2
        if flow and network.get("width", 576) >= 1152:
            maximum_pixels = 524288 if velocity else 393216
    rate = args.rate
    if rate is None:
        rate = 8e-5 if velocity else {"transport": 6e-6, "bridge": 2e-5, "direct": 1.6e-4}[kind]
    if not args.name.replace("_", "").isalnum():
        raise ValueError("Choose a run name of letters, digits and underscores")
    if min(args.seconds, args.warmup) < 1 or maximum_pixels < 256**2:
        raise ValueError("Insufficient training budget")
    if (
        not np.isfinite([rate, args.distribution, args.phase]).all()
        or rate <= 0
        or min(args.phase, args.distribution) < 0
    ):
        raise ValueError("Invalid loss or optimizer settings")
    options = dict(
        alignment=64,
        maximum_pixels=maximum_pixels,
        prewarm_all=True,
        smoke_steps=24,
        critic="features",
        critic_rate=2.5e-5,
        adversarial=0.01,
        jitter=getattr(args, "jitter", 16),
        phase=args.phase,
        image_phase=image_phase,
        representation="dino" if args.distribution or paired or token_ratio else "vgg",
        distribution=args.distribution,
        moment_decay=decay,
        group_width=getattr(args, "group_width", 64),
        dino=paired,
    )
    if velocity:
        options = dict(
            velocity=True,
            pure=0.15,
            alignment=64,
            maximum_pixels=maximum_pixels,
            prewarm_all=True,
            smoke_steps=24,
        )
    elif flow:
        options.update(pixel=0.65, gradient_calls=gradient_calls or 1)
        if train_alignment:
            options["train_alignment"] = True
    if pixel is not None:
        options.update(pixel=pixel)
    if origin is not None:
        options.update(recipe_run=origin)
    options.update(crop_alignment=crop_alignment)
    if margin:
        options.update(margin=margin)
    if token_ratio:
        options.update(token_ratio=token_ratio, ranking=ranking)
    if double_width:
        options.update(double_width=True)
    interval = getattr(args, "save_minutes", None)
    if interval is not None:
        if interval < 1:
            raise ValueError("Choose a positive checkpoint interval in minutes")
        options["save_interval"] = interval * 60
    start = getattr(args, "critic_start", None)
    ramp = getattr(args, "critic_ramp", None)
    hold = getattr(args, "hold", 0.5)
    if not 0 <= hold < 1:
        raise ValueError("Use a decay start fraction in [0,1)")
    options["hold"] = hold
    if velocity and (start is not None or ramp is not None):
        raise ValueError("The velocity stage has no adversarial loss")
    if not velocity:
        start = 0.05 if start is None else start
        ramp = 0.1 if ramp is None else ramp
        if not (0 <= start < 1 and 0 < ramp <= 1 and start + ramp <= 1):
            raise ValueError("The adversarial ramp must fit within the RGB stage")
        options.update(critic_start=start, ramp=ramp)
    return Adaptation(
        name=args.name,
        space=LatentSpace(**info["space"]),
        effort=effort,
        network=network,
        fit=info["fit"],
        initial=relative(args.initial),
        initial_sha256=digest(args.initial),
        manifest=relative(args.manifest),
        manifest_sha256=digest(args.manifest),
        options=options,
        seconds=args.seconds,
        rate=rate,
        warmup=args.warmup,
        seed=args.seed,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Apply a selected Taiga schedule as defaults, with explicit flags taking precedence."""
    selection = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selection.add_argument(
        "--recipe-run",
        type=int,
        help="Reuse an AR12 training schedule, losses and sampler. Provide your own compatible initialization and data.",
    )
    requested, _ = selection.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__, parents=[selection], allow_abbrev=False)
    parser.add_argument(
        "--pixel",
        type=float,
        help="L1 weight in signed RGB. Defaults to 0.65 for variable-time flows and 1 for other RGB decoders.",
    )
    parser.add_argument(
        "--crop-alignment",
        type=int,
        choices=(64, 256),
        help="Alignment for bounded crop dimensions",
    )
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument(
        "--effort",
        choices=("medium", "high"),
        help="Tag a variable-time Ay High flow for deployment. Defaults to the initial effort.",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seconds", type=int, default=3000)
    parser.add_argument(
        "--save-minutes", type=int, help="Save paired raw and EMA weights at this interval"
    )
    parser.add_argument("--rate", type=float)
    parser.add_argument("--warmup", type=int, default=512)
    parser.add_argument(
        "--hold", type=float, default=0.5, help="Start LR decay at this fraction of the clock"
    )
    parser.add_argument(
        "--critic-start",
        type=float,
        help="Start the RGB adversarial ramp at this fraction of the clock",
    )
    parser.add_argument(
        "--critic-ramp", type=float, help="Fraction of the clock to reach full adversarial weight"
    )
    parser.add_argument("--seed", type=int, default=78751)
    parser.add_argument("--distribution", type=float, default=0.2)
    parser.add_argument("--jitter", type=int, choices=(0, 2, 4, 8, 16, 32), default=16)
    parser.add_argument("--moment-decay", type=float, default=0.97)
    parser.add_argument(
        "--group-width",
        type=int,
        choices=(16, 32, 64, 128),
        default=64,
        help="Feature channels per group in the moving covariance estimate",
    )
    parser.add_argument("--paired-dino", type=float, default=0, help="Paired token cosine loss")
    parser.add_argument("--phase", type=float, default=0)
    parser.add_argument(
        "--image-phase",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Measure phase bias per image before averaging the batch",
    )
    parser.add_argument(
        "--margin", type=int, default=0, help="Extra RGB pixels around training crops"
    )
    parser.add_argument("--token-ratio", type=float, default=0, help="DINOv2 to VGG critic weight")
    parser.add_argument(
        "--ranking",
        type=float,
        default=0,
        help="Fraction of token hinge replaced by paired ranking",
    )
    parser.add_argument(
        "--calls", type=int, help="Velocity calls in variable-time RGB training and inference"
    )
    parser.add_argument("--shift", type=float)
    parser.add_argument("--correction", type=float)
    parser.add_argument(
        "--train-alignment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Learn the fitted 3×3 base during variable-time RGB adaptation",
    )
    parser.add_argument(
        "--gradient-calls",
        type=int,
        help="Final sampler calls to differentiate during RGB training",
    )
    parser.add_argument(
        "--double-width", action="store_true", help="Double predictor heads and hidden channels"
    )
    parser.add_argument(
        "--extra-channels", type=int, default=0, help="Widen the one-call Medium readout"
    )
    parser.add_argument(
        "--native-skip",
        action="store_true",
        help="Add native codes to a flow or one-call readout",
    )
    parser.add_argument("--maximum-pixels", type=int)
    parser.add_argument(
        "--velocity",
        action="store_true",
        help="Adapt the High predictor to paired raw Ay labels before RGB training",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    if requested.recipe_run is not None:
        try:
            parser.set_defaults(**recipe_defaults(recipe(requested.recipe_run)))
        except ValueError as error:
            parser.error(str(error))
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    plan = make_plan(args)
    areas, probabilities = buckets(plan)
    print([(size.label, size.batch, sum(probabilities[size])) for size in areas], flush=True)
    if args.check:
        print(plan.space, plan.effort, sum(p.numel() for p in plan.build().parameters()))
        return
    folder = plan.output(args.smoke)
    folder.mkdir(parents=True, exist_ok=args.smoke)
    (folder / "checkpoints").mkdir(exist_ok=args.smoke)
    (folder / "plan.json").write_text(json.dumps(asdict(plan), indent=2) + "\n")
    (folder / "manifest.json").write_bytes(args.manifest.read_bytes())
    with torch.cuda.stream(torch.cuda.Stream()):
        operation, tags = (
            (FlowUpdate, VELOCITY_METRICS) if args.velocity else (rgb_update(plan), MEASUREMENTS)
        )
        train(plan, args.smoke, operation=operation, dataset=NativeMixture, tags=tags)
    weights = restore(folder / "checkpoints" / "model.safetensors")
    print(
        "Reloaded", sum(p.numel() for p in weights.parameters()), "trained parameters", flush=True
    )


if __name__ == "__main__":
    main()
