"""Native and translated Axis evaluation with an additional layer holdout for RGBA."""

import argparse
import json
import time

import cv2
import numpy as np
import torch

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    EXPORTS_DIRECTORY,
    MODELS_DIRECTORY,
)
from stdev.pipelines.ayvae.pretrain.config import AXIS, TEACHER, write_json
from stdev.pipelines.ayvae.pretrain.selection import FOCUS
from stdev.pipelines.ayvae.rgb_source import SOURCES, decode_rgb, load_rgb, pair_root
from stdev.pipelines.ayvae.translator import MING_ROOT, QWEN_ROOT, ROOT, align, restore, run, sample
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE


def save_rgba(path: str, pixels: torch.Tensor) -> None:
    """Straight RGB(A) [3 or 4,H,W] in unit range to a BGRA-ordered OpenCV buffer."""
    array = (pixels.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    assert cv2.imwrite(
        path,
        cv2.cvtColor(array, cv2.COLOR_RGBA2BGRA if array.shape[-1] == 4 else cv2.COLOR_RGB2BGR),
    )


def metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """Return per-image alpha and compositing scores from [1,4,H,W] straight unit RGBA."""
    pred = pred.clamp(0, 1)
    alpha = target[:, 3:]
    error = (pred[:, 3:] - alpha).abs()
    edge = (
        torch.nn.functional.max_pool2d(alpha, 5, 1, 2)
        + torch.nn.functional.max_pool2d(-alpha, 5, 1, 2)
    ) > 0.05
    result = {
        "alpha_mae": error.mean().item(),
        "edge_pixels": edge.sum().item(),
        "edge_error": error[edge].sum().item(),
    }
    for bg in (0, 1):
        delta = (pred[:, :3] - bg) * pred[:, 3:] - (target[:, :3] - bg) * alpha
        result[f"psnr_{bg}"] = float(-10 * torch.log10(delta.square().mean().clamp_min(1e-12)))
    return result


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--target-hff", action="store_true")
    parser.add_argument("--calls", type=int, default=2)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--square", action="store_true")
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("--zero-alpha-noise", action="store_true")
    parser.add_argument(
        "--inspection",
        action="store_true",
        help="Only save full-resolution Axis inspection predictions",
    )
    parser.add_argument("--ming", action="store_true")
    parser.add_argument("--rgb", choices=SOURCES)
    parser.add_argument("--medium", action="store_true")
    parser.add_argument("--paired-speed", action="store_true")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Use fresh Gaussian samples and pair against channels-last native Qwen.",
    )
    parser.add_argument("--rf4", action="store_true")
    parser.add_argument("--release", choices=(*SOURCES, "qwen", "ming", "production"))
    args = parser.parse_args()
    if args.fresh:
        assert args.paired_speed
    if args.paired_speed or (args.medium and not args.release):
        assert not (args.ming or args.rgb or args.target_hff)
        assert not (args.native and args.medium)
    root = pair_root(args.rgb) if args.rgb else MING_ROOT if args.ming else QWEN_ROOT
    name = (args.rgb or ("ming" if args.ming else "qwen")) + ("_square" if args.square else "")
    label = (
        "native"
        if args.native
        else f"{'square' if args.square else 'multi'}_{'raw' if args.raw else 'ema'}_{args.calls}_{args.noise:g}"
        + ("_hff" if args.target_hff else "")
    )
    if args.rf4:
        assert (
            args.paired_speed
            and args.fresh
            and args.calls == 1
            and not args.native
            and not args.square
        )
        name = "qwen_rf4"
        label = label.replace("multi_", "rf4_")
    if args.zero_alpha_noise:
        label += "_a0"
    if args.medium:
        label += "_medium"
    if args.fresh:
        label += "_fresh"
    output = (
        ANALYSIS_OUTPUTS_DIRECTORY / (root.name + ("_speed" if args.paired_speed else "")) / label
    )
    if args.release:
        assert args.calls in (1, 4) and not any(
            (args.raw, args.native, args.square, args.rf4, args.target_hff, args.paired_speed)
        )
        args.noise = 1.0
        args.fresh = True
        args.zero_alpha_noise = True
        args.rgb = args.release if args.release not in ("qwen", "ming") else None
        root = (
            ROOT
            if args.release == "production"
            else pair_root(args.rgb)
            if args.rgb
            else MING_ROOT
            if args.release == "ming"
            else QWEN_ROOT
        )
        name = args.release + ("_rf4" if args.calls == 1 else "")
        label = ("rf1" if args.calls == 1 else "base4") + ("_medium" if args.medium else "_high")
        output = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_release" / args.release / label
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    if args.native:
        from stdev.pipelines.ayvae.rgba_source import decode_source, load_source

        codec = load_rgb(args.rgb) if args.rgb else load_source(args.ming)
    else:
        model, stats = restore(run(name) / ("raw.safetensors" if args.raw else "final.safetensors"))
        assert model.rgba == (not args.rgb)
        if args.paired_speed or args.release:
            model.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        codec = SteppeRGBAVAE(
            EXPORTS_DIRECTORY / "steppe_rgba_vae_wit_v1_bf16.safetensors"
            if args.medium
            else TEACHER
        )
        if args.rgb and args.medium:
            alpha = codec.model.encode_alpha(torch.ones(1, 1, 1024, 1024, device="cuda"))[:, :, 0]
        elif args.rgb:
            codec = codec.model.rgb
    noise = args.noise * torch.randn(
        (8, 32 if args.rgb else 48, 128, 128),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(0),
    )

    if args.zero_alpha_noise:
        noise[:, 32:] = 0

    generator = torch.Generator(device="cuda").manual_seed(917)
    timing = False

    def decode(source: torch.Tensor, slots: list[int], target: torch.Tensor | None) -> torch.Tensor:
        """Packed [B,C,64,64], optional RGB(A) reference [B,C,1024,1024] to straight unit RGB(A)."""
        if args.native:
            decoder = decode_rgb if args.rgb else decode_source
            return torch.cat([decoder(codec, part) for part in source.split(1)])
        base = align(source, stats)
        zeros = torch.zeros(len(source), device="cuda")
        hff = estimate_immerkaer(target) if args.target_hff else zeros
        if timing or args.fresh:
            initial = (
                torch.randn(base.shape, device=base.device, dtype=base.dtype, generator=generator)
                * args.noise
                if args.noise
                else torch.zeros_like(base)
            )
            if args.zero_alpha_noise:
                initial[:, 32:] = 0
        else:
            initial = noise[slots]
        residual = sample(
            model,
            source,
            base,
            initial,
            hff,
            torch.full_like(zeros, args.target_hff, dtype=torch.bool),
            zeros + 1,
            calls=args.calls,
        )
        raw = (base + stats["std"] * residual) * stats["scale"] + stats["center"]
        if args.rgb and args.medium:
            raw = torch.cat([raw, alpha.expand(len(raw), -1, -1, -1)], 1)
            return torch.cat([codec.decode_raw(part[:, :, None])[:, :3] for part in raw.split(2)])
        decoder = codec.decode if args.rgb else codec.decode_raw
        return torch.cat([decoder(part[:, :, None]) for part in raw.split(2)])

    if args.paired_speed:
        from stdev.pipelines.ayvae.rgba_source import load_source

        native = codec if args.native else load_source(False)
        if args.fresh:
            torch.nn.utils.convert_conv2d_weight_memory_format(native.model, torch.channels_last)
        inputs = torch.tensor(
            np.load(root / "axis0.npy", mmap_mode="r")[:25], device="cuda"
        ).float()
        times = {"native": [], "candidate": []}
        timing = True
        for i, source in enumerate(inputs.split(1)):
            for key in list(times) if i % 2 else list(reversed(times)):
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = (
                    native.decode(source[:, :, None])
                    if key == "native"
                    else decode(source, [0], None)
                )
                torch.cuda.synchronize()
                elapsed = 1000 * (time.perf_counter() - start)
                assert result.shape == (1, 4, 1024, 1024) and result.isfinite().all()
                if i >= 5:
                    times[key].append(elapsed)
        timing = False
        generator.manual_seed(917)
        del native, inputs, result
        write_json(output / "speed.json", times)
        print(label, {key: float(np.median(values)) for key, values in times.items()}, flush=True)

    if args.inspection:
        dest = output.parent / "comparison" / label
        dest.mkdir(parents=True, exist_ok=True)
        arrays = [np.load(root / f"axis{rank}.npy", mmap_mode="r") for rank in range(8)]
        rgb = np.load(AXIS / "rgb.npy", mmap_mode="r")
        for i in FOCUS:
            source = torch.tensor(arrays[i % 8][i // 8 : i // 8 + 1], device="cuda").float()
            target = (
                torch.tensor(rgb[i : i + 1], device="cuda").permute(0, 3, 1, 2).float() / 255
                if args.target_hff
                else None
            )
            save_rgba(str(dest / f"{i:04d}.png"), decode(source, [i % 8], target)[0])
        return
    if not args.rgb:
        idx = len(json.loads((root / "plan.json").read_text())["records"]) - 1
        rows = []
        for rank in range(8):
            cache = root / f"{idx}_{rank}.npy"
            if not cache.exists():
                cache = cache.with_suffix(".holdout.npy")
            pairs = np.load(cache, mmap_mode="r")
            for start in range(0, 16, 2):
                ref = np.load(root / f"validation_{rank}_{start}.npy")
                target = torch.tensor(ref, device="cuda").permute(0, 3, 1, 2).float() / 255
                source = torch.nn.functional.pixel_unshuffle(
                    torch.tensor(pairs[start : start + 2, :16], device="cuda").float(), 2
                )
                prediction = decode(source, [rank, rank], target)
                for j in range(2):
                    rows.append(
                        dict(
                            transparent=j == 0, **metrics(prediction[j : j + 1], target[j : j + 1])
                        )
                    )
                if rank < 2:
                    save_rgba(str(output / f"layer_{rank}_{start}.png"), prediction[0])
                    if args.native:
                        save_rgba(str(output / f"truth_{rank}_{start}.png"), target[0])
        summary = {}
        for flag in [True, False]:
            subset = [r for r in rows if r["transparent"] == flag]
            summary["layers" if flag else "opaque"] = dict(
                alpha_mae=np.mean([r["alpha_mae"] for r in subset]),
                edge_mae=sum(r["edge_error"] for r in subset)
                / max(1, sum(r["edge_pixels"] for r in subset)),
                composite_psnr=np.mean([r[f"psnr_{bg}"] for r in subset for bg in [0, 1]]),
            )
        write_json(output / "holdout.json", dict(summary=summary, rows=rows))
        print(summary, flush=True)
        if args.holdout_only:
            return
    arrays = [np.load(root / f"axis{rank}.npy", mmap_mode="r") for rank in range(8)]
    rgb = np.load(AXIS / "rgb.npy", mmap_mode="r")

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """CPU Axis indices [B] to straight unit-scale RGB [B,3,1024,1024]."""
        ids = indices.tolist()
        source = torch.tensor(np.stack([arrays[i % 8][i // 8] for i in ids]), device="cuda").float()
        target = (
            torch.tensor(rgb[ids], device="cuda").permute(0, 3, 1, 2).float() / 255
            if args.target_hff
            else None
        )
        pred = decode(source, [i % 8 for i in ids], target)
        for i, image in zip(ids, pred, strict=True):
            if i in FOCUS:
                _, x, y = FOCUS[i]
                x, y = min(896, max(128, x)), min(896, max(128, y))
                save_rgba(
                    str(output / f"{i:04d}.png"), image[:, y - 128 : y + 128, x - 128 : x + 128]
                )
        return pred[:, :3]

    dataset = ImageBenchmarkSet(AXIS, (), 1000)
    evaluator = build_fid_evaluator(dataset, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)
    start = time.monotonic()
    scores = evaluate_quality(predict, dataset, evaluator, 1024, None, 0)
    write_json(output / "scores.json", dict(**scores, seconds=time.monotonic() - start))
    print(label, scores)


if __name__ == "__main__":
    main()
