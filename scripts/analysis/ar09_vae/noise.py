"""Decode perturbations relative to AR04 mean channel std and per-channel normalization."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from stdev.benchmark.metrics import ciede2000, rgb_to_lab
from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise"


def model_for(name: str, device: str) -> nn.Module:
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if name == "kvae":
        from stdev.vaes.kvae_image_3_0_vae import KVAEImage30VAE

        return KVAEImage30VAE(str(MODELS_DIRECTORY / "KVAE-2D-3.0"), device=device, dtype=dtype)
    if name in {"flux2", "flux2_small"}:
        from stdev.vaes.flux_2_vae import Flux2VAE

        path = "FLUX.2-klein-4B/vae" if name == "flux2" else "FLUX.2-small-decoder"
        return Flux2VAE(str(MODELS_DIRECTORY / path), device=device, dtype=dtype)
    if name == "qwen":
        from stdev.vaes.qwen_image_2_1_vae import QwenImage21VAE

        return QwenImage21VAE(
            str(MODELS_DIRECTORY / "Qwen-Image-2.1" / "vae"), device=device, dtype=dtype
        )
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    if device == "cuda":
        return run.load(False)
    model = run.build()
    model.load_state_dict(
        torch.load(
            run.directory() / "checkpoints" / "model.pt", map_location="cpu", weights_only=True
        )
    )
    if any(buffer.ndim == 5 for buffer in model.buffers(recurse=False)):
        model.encoder.to(memory_format=torch.channels_last)
        model.decoder.to(memory_format=torch.channels_last)
        return model.eval()
    return model.eval().to(memory_format=torch.channels_last)


def load_images(source: str, count: int, size: int) -> torch.Tensor:
    """Return CPU RGB float32 [N,3,size,size] in [0,1] from evenly spaced 1024² images."""
    start = (1024 - size) // 2
    region = slice(start, start + size)
    if source == "axis":
        array = np.load(
            BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r"
        )
        rgb = array[np.linspace(0, len(array) - 1, count).round().astype(int), region, region]
    else:
        shards = [
            np.load(path, mmap_mode="r")
            for path in sorted((TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k").glob("*.npy"))
        ]
        indices = np.linspace(0, 49690, count).round().astype(int)
        rgb = np.stack([shards[index // 629][index % 629, region, region] for index in indices])
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255


def encode(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """RGB float [N,3,H,W] in [0,1] to latent means [N,C,h,w], standard wrapper space."""
    if hasattr(model, "posterior"):
        return model.posterior((images * 2 - 1).to(next(model.parameters()).dtype))[0].float()
    if model.pixel_channels == 4:
        images = torch.cat((images, torch.ones_like(images[:, :1])), 1)
    return model.encode(images)[:, :, 0]


def decode(model: nn.Module, latents: torch.Tensor, offset: int = 0) -> torch.Tensor:
    """Float [N,C,h,w] to clipped RGB [N,3,H,W] in [0,1] with paired sampler noise."""
    if hasattr(model, "sampler"):
        devices = [latents.device.index] if latents.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            if latents.is_cuda:
                with torch.cuda.device(latents.device):
                    torch.cuda.manual_seed(9000 + offset)
            else:
                torch.random.default_generator.manual_seed(9000 + offset)
            return decode_rgb(model, latents)
    return decode_rgb(model, latents)


def decode_rgb(model: nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """Float [N,C,h,w] to clipped RGB [N,3,H,W] in [0,1]."""
    if hasattr(model, "reconstruct"):
        return (
            (model.reconstruct(latents.to(next(model.parameters()).dtype)).float() + 1) / 2
        ).clamp(0, 1)
    return model.decode(latents.unsqueeze(2))[:, :3].clamp(0, 1)


def metrics(clean: torch.Tensor, noisy: torch.Tensor) -> dict[str, list[float]]:
    """Compare RGB [N,3,H,W] in [0,1] at full resolution and after 16×16 pooling."""
    psnr = -10 * (clean - noisy).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    original = functional.avg_pool2d(clean, 16)
    changed = functional.avg_pool2d(noisy, 16)
    delta = ciede2000(rgb_to_lab(original.double()), rgb_to_lab(changed.double())).flatten(1)
    return dict(
        psnr=psnr.tolist(),
        mean_delta=delta.mean(1).tolist(),
        p99_delta=delta.quantile(0.99, dim=1).tolist(),
    )


def evaluate(
    model: nn.Module, images: torch.Tensor, args: argparse.Namespace, folder: Path
) -> dict:
    """Evaluate evenly spaced examples from calibration RGB [N,3,H,W] in [0,1]."""
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
    from seams import gradient_profile, phase_profile, summarize

    period = 16 if getattr(model, "spatial_compression", 8) == 16 else 8
    batch = args.batch
    z = torch.cat([encode(model, x.to(args.device)).cpu() for x in images.split(batch)])
    deviation = z.std((0, 2, 3), keepdim=True)
    assert deviation.min() > 0 and torch.isfinite(deviation).all()
    indices = torch.linspace(0, len(z) - 1, args.decode_count).round().long()
    latents = z[indices]
    generator = torch.Generator().manual_seed(9)
    white = torch.randn(latents.shape, generator=generator)
    smooth = functional.interpolate(
        functional.avg_pool2d(white, 4), scale_factor=4, mode="bilinear", align_corners=False
    )
    smooth = smooth / smooth.square().mean((1, 2, 3), keepdim=True).sqrt()
    conditions = {}
    for mode, scale in [("mean", deviation.mean()), ("channel", deviation)]:
        for fraction in [10] if args.quick else [2, 5, 10, 20]:
            conditions[f"{mode}_{fraction}"] = white * scale * (fraction / 100)
        conditions[f"{mode}_smooth"] = smooth * scale * 0.1
    if hasattr(model, "basis"):
        dc = model.basis.detach().float().cpu().sum((-2, -1)).norm(dim=1) > 1
        if dc.any():
            mask = dc.view(1, -1, 1, 1)
            conditions["dc_only"] = conditions["channel_10"] * mask
            conditions["other_only"] = conditions["channel_10"] * ~mask
            conditions["channel_equal_rms"] = conditions["channel_10"] * (
                deviation.mean() / deviation.square().mean().sqrt()
            )
            conditions["dc_reduced"] = conditions["channel_10"] * torch.where(mask, 0.2, 1.0)
    if not args.quick:
        low_images = (functional.avg_pool2d((images * 255).round(), 2) + 0.5).floor() / 255
        low = torch.cat([encode(model, x.to(args.device)).cpu() for x in low_images.split(batch)])
        residual = z - functional.interpolate(
            low, scale_factor=2, mode="bilinear", align_corners=False
        )
        conditions["residual"] = white * residual.std((0, 2, 3), keepdim=True) * 0.1
        flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1]).double()
        flat -= flat.mean(0)
        _, basis = torch.linalg.eigh(flat.T @ flat)
        for label, components in zip(("bottom", "top"), basis.float().chunk(2, dim=1), strict=True):
            projection = components @ components.T
            conditions[label] = functional.conv2d(white, projection[:, :, None, None]) * (
                2**0.5 * deviation.mean() * 0.1
            )
    clean = torch.cat(
        [
            decode(model, x.to(args.device), index * batch).cpu()
            for index, x in enumerate(latents.split(batch))
        ]
    )
    results = {}
    seams = {
        "clean": summarize(
            gradient_profile(clean - images[indices], period),
            phase_profile(clean - images[indices], period),
        )
    }
    for name, noise in conditions.items():
        data = {}
        gradients = []
        pixel_energy = []
        for start in range(0, len(latents), batch):
            block = slice(start, start + batch)
            result = decode(model, (latents[block] + noise[block]).to(args.device), start)
            reference = clean[block].to(args.device)
            error = result - reference
            gradients.append(gradient_profile(error, period).cpu())
            pixel_energy.append(phase_profile(error, period).cpu())
            for key, values in metrics(reference, result).items():
                data.setdefault(key, []).extend(values)
        row = dict(
            latent_rms=float(noise.square().mean().sqrt()),
            mean_psnr=float(np.mean(data["psnr"])),
            worst_psnr=min(data["psnr"]),
            delta=float(np.mean(data["mean_delta"])),
            p99_delta=float(np.mean(data["p99_delta"])),
            worst_p99_delta=max(data["p99_delta"]),
            per_image=data,
        )
        assert np.isfinite(row["mean_psnr"])
        results[name] = row
        seams[name] = summarize(torch.cat(gradients), torch.cat(pixel_energy))
        print(
            folder.name,
            name,
            *(
                round(row[k], 3)
                for k in ("mean_psnr", "worst_psnr", "delta", "p99_delta", "worst_p99_delta")
            ),
            flush=True,
        )
    return dict(
        settings=vars(args),
        sampler=getattr(model, "sampler", "posterior mean"),
        deviation=deviation.flatten().tolist(),
        indices=indices.tolist(),
        results=results,
        seams=seams,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--source", default="4klsdb", choices=["4klsdb", "axis"])
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--decode-count", type=int, default=24)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    assert args.count >= 2 and args.batch > 0
    assert 1 <= args.decode_count <= args.count and args.size % 64 == 0 and 0 < args.size <= 1024
    images = load_images(args.source, args.count, args.size)
    for name in args.models:
        model = model_for(name, args.device)
        folder = (
            OUTPUT
            / f"{args.source}_{args.size}_{args.count}_{args.decode_count}_{args.device}{'_quick' if args.quick else ''}"
            / name
        )
        folder.mkdir(parents=True, exist_ok=True)
        result = evaluate(model, images, args, folder)
        (folder / "metrics.json").write_text(json.dumps(result, indent=2))
        del model


if __name__ == "__main__":
    main()
