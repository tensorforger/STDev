"""Full Axis v1 same-resolution comparison on fixed RGB noise slots."""

import argparse
import time

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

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
from stdev.pipelines.ayvae.translator import ROOT, align, batch, restore, run, sample
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE


@torch.inference_mode()
def main() -> None:
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--calls", type=int, default=4)
    parser.add_argument("--medium", action="store_true")
    parser.add_argument("--target-hff", action="store_true")
    parser.add_argument("--guidance", type=float, default=1.0)
    args = parser.parse_args()
    if args.guidance != 1 and not args.target_hff:
        parser.error("Specify --target-hff when using guidance")
    if (args.target_hff or args.medium) and args.name != "production":
        parser.error("Additional probes require production flow")
    name = args.name
    variant = "raw" if args.raw else "final"
    label = name if not args.raw and args.noise == 1 else f"{name}_{variant}_{args.noise:g}"
    is_flow = name in ("quality", "flow", "production") or name.startswith("q012")
    if name.startswith("q012") and name.endswith("reg") and args.calls != 1:
        parser.error("Direct regression uses one call")
    if args.calls != 4:
        if args.calls < 1 or not is_flow:
            parser.error("Choose positive calls with a flow checkpoint")
        label += f"_n{args.calls}"
    if args.target_hff:
        label += f"_hff{args.guidance:g}"
        references = np.load(AXIS / "rgb.npy", mmap_mode="r")
    if args.medium:
        label += "_medium"
    directory = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_flux_v1" / label
    directory.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    cv2.setNumThreads(1)
    data = [np.load(ROOT / f"axis{i}.npy", mmap_mode="r") for i in range(8)]
    oracle = np.load(AXIS / "ay_rgb.npy", mmap_mode="r")
    if name == "flux":
        from stdev.vaes.flux_2_vae import Flux2VAE
        from stdev.weights import WEIGHTS_BY_NAME

        codec = Flux2VAE(
            str(WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory), dtype=torch.bfloat16
        )
    elif args.medium:
        codec = SteppeRGBAVAE(EXPORTS_DIRECTORY / "steppe_rgba_vae_wit_v1_bf16.safetensors").model
        alpha = codec.encode_alpha(torch.ones(1, 1, 1024, 1024, device="cuda"))
    else:
        codec = SteppeRGBAVAE(TEACHER).model.rgb
    stats = load_file(ROOT / "ridge.safetensors", device="cuda:0")
    if name not in ("ay", "flux", "ridge"):
        model, stats = restore(
            ROOT / f"{name}.safetensors" if "_" in name else run(name) / f"{variant}.safetensors"
        )
    noise = args.noise * torch.randn(
        (8, 32, 128, 128), generator=torch.Generator(device="cuda").manual_seed(0), device="cuda"
    )

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """CPU indices [B] to RGB [B,3,1024,1024] in unit range before clipping."""
        ids = indices.tolist()
        raw = batch(data, ids)
        if name == "ay":
            raw = torch.tensor(oracle[ids], device="cuda").float()
        elif name != "flux":
            base = align(raw, stats)
            if name != "ridge":
                zero = torch.zeros(len(ids), device="cuda")
                hff = (
                    estimate_immerkaer(
                        torch.tensor(references[ids], device="cuda").permute(0, 3, 1, 2).float()
                        / 255
                    )
                    if args.target_hff
                    else zero
                )
                base = base + stats["std"] * sample(
                    model,
                    raw,
                    base,
                    noise[indices.cuda() % 8],
                    hff,
                    torch.full_like(zero, args.target_hff, dtype=torch.bool),
                    zero + args.guidance,
                    calls=args.calls,
                )
            raw = base * stats["scale"] + stats["center"]
        if args.medium:
            raw = torch.cat([raw, alpha[:, :, 0].expand(len(ids), -1, -1, -1)], 1)
        images = torch.cat([codec.decode(part[:, :, None]) for part in raw.split(2)])
        if args.medium:
            images = images[:, :3]
        if images.ndim == 5:
            images = images[:, :, 0]
        for i, image in zip(ids, images, strict=True):
            if i in FOCUS:
                _, x, y = FOCUS[i]
                x, y = min(896, max(128, x)), min(896, max(128, y))
                crop = image[:, y - 128 : y + 128, x - 128 : x + 128]
                assert cv2.imwrite(
                    str(directory / f"{i:04d}.png"),
                    (crop.clamp(0, 1) * 255)
                    .round()
                    .byte()
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()[:, :, ::-1],
                )
        return images

    dataset = ImageBenchmarkSet(AXIS, (), 1000)
    evaluator = build_fid_evaluator(dataset, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)
    scores = evaluate_quality(predict, dataset, evaluator, 1024, None, 0)
    write_json(
        directory / "scores.json",
        dict(
            **scores,
            noise=args.noise,
            calls=args.calls if is_flow else None,
            raw=args.raw,
            medium=args.medium,
            target_hff=args.target_hff,
            guidance=args.guidance,
            seconds=time.monotonic() - start,
        ),
    )
    print(label, scores)


if __name__ == "__main__":
    main()
