"""Independent decoder replays and ordered patch features for paired image sensitivity."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional

from stdev.benchmark.fid import FIDEvaluator, split_into_patches
from stdev.benchmark.image_quality import (
    FID_PATCH_SIZE,
    QUALITY_BATCH_SIZE,
    ImageBenchmarkSet,
    build_fid_evaluator,
    save_image,
)
from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    MODELS_DIRECTORY,
    RESEARCH_DIRECTORY,
)
from stdev.vaes.taiga import TaigaDecoder

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from benchmark import AXIS, DIGEST, SAMPLES, Decoder, timing, write
from references import reference, split

HOLDOUT = BENCHMARK_DATA_DIRECTORY / "taiga_holdout_4klsdb_1k"
FROZEN = "beea2ac6df1e3bab34a6baf89cc2d1b3f478213e0a8b37ae845e9caf5b8e43f7"
DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "confirmation"


def data_for(dataset: Path) -> tuple[Tensor, FIDEvaluator]:
    """Validate the frozen ordering and return CPU [1000,1024,1024,3] byte RGB and the standard evaluator."""
    truth = np.load(dataset / "rgb.npy", mmap_mode="c")
    expected = DIGEST if dataset == AXIS else FROZEN
    if hashlib.sha256(truth).hexdigest() != expected or truth.shape != (1000, 1024, 1024, 3):
        raise ValueError(dataset)
    images = ImageBenchmarkSet(dataset, ())
    if len(images) != len(truth):
        raise ValueError(dataset)
    evaluator = build_fid_evaluator(images, BENCHMARK_CACHE_DIRECTORY / dataset.name, 1024)
    return torch.from_numpy(truth), evaluator


def publish(directory: Path, name: str, arrays: dict[str, Tensor], metadata: dict) -> None:
    """Write ordered per-image arrays and their verified source metadata."""
    temporary = directory / (name + ".pending")
    save_file(arrays, temporary)
    temporary.replace(directory / (name + ".safetensors"))
    write(directory / (name + ".json"), metadata)
    print(json.dumps({k: v for k, v in metadata.items() if k != "times_ms"}), flush=True)


def real_features(truth: Tensor, evaluator: FIDEvaluator, folder: Path) -> None:
    """[1000,1024,1024,3] byte RGB to [1000,16,2048] ordered Inception features."""
    features = []
    network = evaluator.metrics[FID_PATCH_SIZE].inception
    for pixels in truth.split(QUALITY_BATCH_SIZE):
        patches = split_into_patches(pixels.cuda().permute(0, 3, 1, 2), FID_PATCH_SIZE)
        features.append(network(patches).float().cpu().reshape(len(pixels), 16, 2048))
    values = torch.cat(features)
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite real patch feature")
    publish(
        folder,
        "real",
        dict(features=values),
        dict(dataset=folder.name, count=len(truth), name="real"),
    )


def texture(image: Tensor, truth: Tensor) -> dict[str, Tensor]:
    """Measure luma texture in byte levels from paired rounded [B,3,1024,1024] RGB in [0,1].

    Returns an uncentered [B,16,16] error grid, [B,2,3] total and internal
    boundary gradients for prediction and target, [B,2] flat-region energies
    in squared levels, and [B] counts of flat pixels.
    """
    coefficients = image.new_tensor([0.299, 0.587, 0.114]).reshape(1, 3, 1, 1) * 255
    luma = (torch.cat((image, truth)) * coefficients).sum(1)
    output, reference = luma.chunk(2)
    grid = (output - reference).unflatten(1, (-1, 16)).unflatten(3, (-1, 16))
    phase = grid.mean((1, 3))
    horizontal = luma.diff(dim=2).abs()
    vertical = luma.diff(dim=1).abs().transpose(1, 2)
    edges = horizontal + vertical
    intensity = torch.stack(
        [edges[..., period - 1 :: period].sum((1, 2)) for period in (1, 16, 64)], dim=1
    )
    regions = reference.unflatten(1, (-1, 16)).unflatten(3, (-1, 16))
    textured = regions.var((2, 4), correction=0) >= 4
    pixels = textured.repeat_interleave(16, 1).repeat_interleave(16, 2)
    flat = functional.max_pool2d(pixels.float(), 5, 1, 2) == 0
    blurred = functional.avg_pool2d(functional.pad(luma, (1, 1, 1, 1), mode="reflect"), 3, 1)
    energy = (luma - blurred).square().reshape(2, len(image), *image.shape[2:])
    return dict(
        phase_error=phase,
        boundary_gradient=torch.stack(intensity.chunk(2), 1),
        flat_power=(energy * flat).sum((2, 3)).T.contiguous(),
        flat_pixels=flat.sum((1, 2)),
    )


def texture_summary(arrays: dict[str, Tensor]) -> dict[str, float]:
    """Reduce the ordered image statistics from texture into dataset-wide diagnostics."""
    phase = arrays["phase_error"].double().mean(0)
    intensity = arrays["boundary_gradient"].double().sum(0)
    concentration = intensity[:, 1:] / intensity[:, :1].clamp_min(1e-12)
    normalized = concentration[0] / concentration[1].clamp_min(1e-12)
    power = arrays["flat_power"].double().sum(0)
    noise = (power / arrays["flat_pixels"].sum().clamp_min(1)).sqrt()
    return dict(
        phase_rms_levels=phase.std(correction=0).item(),
        boundary_ratio_16=normalized[0].item(),
        boundary_ratio_64=normalized[1].item(),
        flat_rms_levels=noise[0].item(),
        flat_truth_rms_levels=noise[1].item(),
    )


class RGBRecorder:
    """Stream a complete package replay to disk without retaining CUDA tensors."""

    def __init__(self, path: Path, shape: tuple[int, ...]) -> None:
        if path.exists():
            raise FileExistsError(path)
        if len(shape) != 4 or shape[-1] != 3 or min(shape) <= 0:
            raise ValueError(shape)
        path.parent.mkdir(exist_ok=True, parents=True)
        self.path = path
        self.pending = path.with_suffix(".pending.npy")
        self.values = np.lib.format.open_memmap(
            self.pending, mode="w+", dtype=np.uint8, shape=shape
        )
        self.content = hashlib.sha256()
        self.count = 0

    def add(self, start: int, image: Tensor) -> None:
        """Append [B,3,H,W] float RGB in [0,1] after byte rounding, in contiguous image order."""
        if start != self.count or self.count + len(image) > len(self.values):
            raise ValueError("Unexpected image order or count")
        chunk = image.mul(255).round().byte().permute(0, 2, 3, 1).contiguous().cpu().numpy()
        if chunk.shape[1:] != self.values.shape[1:]:
            raise ValueError(chunk.shape)
        self.values[start : start + len(chunk)] = chunk
        self.content.update(chunk)
        self.count += len(chunk)

    def finish(self) -> str:
        """Commit only after all images have been saved. Hash only their HWC byte contents."""
        if self.count != len(self.values):
            raise ValueError("Incomplete ordered replay")
        self.values.flush()
        del self.values
        self.pending.replace(self.path)
        return self.content.hexdigest()


def replay(
    decode: Decoder,
    truth: Tensor,
    codes: Tensor,
    evaluator: FIDEvaluator,
    seed: int,
    examples: Path | None = None,
    fidelity: bool = False,
    replica: Path | None = None,
) -> tuple[dict, dict[str, Tensor]]:
    """Evaluate CPU clean means [1000,C,h,w] against 1000 HWC byte targets. Save [1000,16,2048] features."""
    features = []
    psnr = []
    bias = []
    errors = []
    energy = []
    details = []
    if fidelity:
        from full_reference import build, measure

        perceptual = build(torch.device("cuda"))
        comparisons = []

    def observe(module: nn.Module, arguments: tuple[Tensor, ...], output: Tensor) -> None:
        """Collect Inception's [B*16,2048] features in input order on the host."""
        features.append(output.detach().float().cpu().reshape(-1, 16, 2048))

    recorder = RGBRecorder(replica, tuple(truth.shape)) if replica is not None else None
    hook = evaluator.metrics[FID_PATCH_SIZE].inception.register_forward_hook(observe)
    torch.manual_seed(seed)
    try:
        batches = zip(truth.split(QUALITY_BATCH_SIZE), codes.split(QUALITY_BATCH_SIZE), strict=True)
        for index, (targets, inputs) in enumerate(batches):
            prediction = decode(inputs.cuda()).float()
            if not prediction.isfinite().all() or prediction.shape != (len(targets), 3, 1024, 1024):
                raise ValueError("Invalid output")
            image = prediction.clamp(0, 1).mul(255).round().div(255)
            target = targets.cuda().permute(0, 3, 1, 2).float() / 255
            error = image - target
            details.append({key: value.cpu() for key, value in texture(image, target).items()})
            if fidelity:
                distances = measure(image, target, perceptual)
                comparisons.append({key: value.cpu() for key, value in distances.items()})
            mean_square = error.double().square().mean((1, 2, 3)).clamp_min(1e-12)
            psnr.append((-10 * mean_square.log10()).cpu())
            bias.append(error.mean((2, 3)).abs().mean(1).mul(255).cpu())
            errors.append(error.abs().mean((1, 2, 3)).mul(255).cpu())
            energy.append(
                torch.stack(
                    [pixels.diff(dim=-1).square().sum() for pixels in (image, target)]
                ).cpu()
            )
            evaluator.update(image)
            if recorder is not None:
                recorder.add(index * QUALITY_BATCH_SIZE, image)
            if examples is not None:
                for offset, pixels in enumerate(image):
                    number = index * QUALITY_BATCH_SIZE + offset
                    if number in SAMPLES:
                        save_image(pixels, examples / f"{number:04d}.png")
        scores = evaluator.compute()
    finally:
        hook.remove()
    predicted, actual = torch.stack(energy).double().sum(0)
    arrays = dict(
        features=torch.cat(features),
        psnr=torch.cat(psnr),
        color_bias=torch.cat(bias),
        rgb_mae=torch.cat(errors),
    )
    if fidelity:
        arrays.update({k: torch.cat([batch[k] for batch in comparisons]) for k in comparisons[0]})
    if arrays["features"].shape != (1000, 16, 2048) or not all(
        t.isfinite().all() for t in arrays.values()
    ):
        raise ValueError("Invalid replay features")
    scores.update(
        {key: value.double().mean().item() for key, value in arrays.items() if key != "features"}
    )
    scores["gradient_rms_ratio"] = float((predicted / actual).sqrt())
    arrays.update({key: torch.cat([batch[key] for batch in details]) for key in details[0]})
    scores.update(texture_summary(arrays))
    if recorder is not None:
        scores["rgb_sha256"] = recorder.finish()
    return scores, arrays


def choose(args: argparse.Namespace) -> tuple[str, str, Decoder, dict]:
    if args.package:
        package = TaigaDecoder(args.package)
        name = args.package.stem
        if args.package.parent.name == package.metadata["run"]:
            name = f"trial_{package.metadata['run']}_{name}"
        model = package.model
        sampler = "direct"
        if hasattr(model, "calls"):
            sampler = f"{model.calls} calls, shift {model.shift}, correction {model.correction}"
        elif hasattr(model, "noise"):
            sampler = "fixed RF readout"
        with args.package.open("rb") as file:
            fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        info = dict(
            weights=args.package.name,
            sha256=fingerprint,
            sampler=sampler,
            noise=getattr(model, "noise", None),
            effort=package.effort,
            run=package.metadata["run"],
            parameters=sum(p.numel() for p in model.parameters()),
            graph=args.graph,
        )
        decode = split(package.decode, 4 if sampler == "direct" else 2)
        if args.graph:
            size = 1024 // package.stride
            shape = (1, package.channels, size, size)
            replay = package.capture(
                torch.zeros(shape, device=package.device),
                fuse_preview=args.fuse_preview,
                optimized=args.optimized,
                fused_context=args.fused_context,
                fused_rgb=args.fused_rgb,
            )
            if args.fused_context:
                info.update(fused_context=True)
                name += "_context"
            if args.fused_rgb:
                info.update(fused_rgb=True, fresh_rgb=replay.final_projection is not None)
                name += "_rgb"
            if args.optimized:
                info.update(optimized=True)
                name += "_optimized"
            if args.fuse_preview:
                info.update(fused=True, sampler="direct, fused preview")
                name += "_fused"
            info.update(
                graph_pool_mib=replay.pool_bytes / 2**20, graph_mib=replay.resident_bytes / 2**20
            )
            decode = split(replay, 1)
            name += "_graph"
        return name, package.source, decode, info
    if args.reference:
        source, decode, metadata = reference(args.reference)
        return args.reference, source, decode, metadata
    run = load_run(PHASE / "runs" / f"run_{args.run:04d}.py")
    decode, metadata = run.decoder(args.checkpoint, False)
    return run.get_name() + "_" + args.checkpoint, run.source, decode, metadata


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("axis", "holdout"), default="axis")
    sub = parser.add_mutually_exclusive_group(required=True)
    sub.add_argument("--real", action="store_true")
    sub.add_argument("--reference")
    sub.add_argument("--run", type=int)
    sub.add_argument("--package", type=Path)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--fuse-preview", action="store_true")
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--fused-context", action="store_true")
    parser.add_argument("--fused-rgb", action="store_true")
    parser.add_argument(
        "--fidelity",
        action="store_true",
        help="Include AlexNet LPIPS and 32-pixel block color distances",
    )
    parser.add_argument(
        "--record-rgb",
        action="store_true",
        help="Retain ordered bytes for a multi-seed noise decomposition",
    )
    parser.add_argument("--seed", type=int, default=917)
    parser.add_argument("--checkpoint", default="model")
    arguments = parser.parse_args()
    if arguments.record_rgb and not arguments.package:
        parser.error("Use --package with --record-rgb")
    if arguments.fidelity:
        if arguments.real:
            parser.error("Select a reconstruction for full-reference metrics")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    if arguments.graph and not arguments.package:
        parser.error("Select --package for graph replay")
    if arguments.fuse_preview and not arguments.graph:
        parser.error("Select --graph for a fused preview")
    if arguments.optimized and (not arguments.graph or arguments.fuse_preview):
        parser.error("Use --graph --optimized without --fuse-preview")
    if arguments.fused_rgb and not arguments.fused_context:
        parser.error("Use --fused-context with --fused-rgb")
    if arguments.fused_context and not arguments.optimized:
        parser.error("Use --graph --optimized with --fused-context")
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.manual_seed(arguments.seed)
    dataset = AXIS if arguments.dataset == "axis" else HOLDOUT
    folder = DESTINATION / dataset.name
    folder.mkdir(parents=True, exist_ok=True)
    truth, evaluator = data_for(dataset)
    if arguments.real:
        real_features(truth, evaluator, folder)
        return
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    method, source, decode, options = choose(arguments)
    name = f"{method}_{arguments.seed}"
    if (folder / (name + ".json")).exists():
        raise FileExistsError(name)
    resident = (torch.cuda.memory_allocated() - before) / 2**20
    codes = torch.from_numpy(np.load(dataset / f"{source}.npy", mmap_mode="c"))
    if len(codes) != 1000 or codes.dtype != torch.float32:
        raise ValueError(source)
    metadata = dict(
        name=name,
        source=source,
        dataset=dataset.name,
        count=1000,
        hff=None,
        seed=arguments.seed,
        weights_mib=resident,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        **options,
    )
    metadata.update(timing(decode, codes, False))
    scores, arrays = replay(
        decode,
        truth,
        codes,
        evaluator,
        arguments.seed,
        fidelity=arguments.fidelity,
        replica=folder / "replicas" / (name + ".npy") if arguments.record_rgb else None,
    )
    publish(folder, name, arrays, metadata | scores)


if __name__ == "__main__":
    main()
