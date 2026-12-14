"""AR09 latent diagnostics. A linear 2× probe cannot substitute for training Steppe."""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    MODELS_DIRECTORY,
    RESEARCH_DIRECTORY,
)

SET = "axis_v1_1k_flux2_2x"


def load_model(name: str) -> nn.Module:
    if name == "kvae":
        from stdev.vaes.kvae_image_3_0_vae import KVAEImage30VAE

        model = KVAEImage30VAE(str(MODELS_DIRECTORY / "KVAE-2D-3.0"), device="cpu")
        del model.model.decoder
        model.model.to(memory_format=torch.channels_last)
        return model.eval()
    elif name == "flux2":
        from stdev.vaes.flux_2_vae import Flux2VAE

        model = Flux2VAE(str(MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae"), device="cpu")
        del model.model.decoder
    else:
        run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
        model = run.build()
        model.load_state_dict(
            torch.load(
                run.directory() / "checkpoints" / "model.pt", map_location="cpu", weights_only=True
            )
        )
    return model.eval().to(memory_format=torch.channels_last)


def encode(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Floating RGB [B,3,H,W] in [0,1] to means [B,32,H/8,W/8]."""

    def batch_mean(batch: torch.Tensor) -> torch.Tensor:
        """Floating RGB [B,3,H,W] in [0,1] to means [B,32,H/8,W/8]."""
        if hasattr(model, "posterior"):
            return model.posterior((batch * 2 - 1).to(next(model.parameters()).dtype))[0]
        return model.encode(batch)[:, :, 0]

    return torch.cat([batch_mean(batch) for batch in images.split(2)])


def per_channel(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU latent samples [B,C,H,W] to mean and std [1,C,1,1]."""
    deviation, center = torch.std_mean(values, dim=(0, 2, 3), keepdim=True)
    return center, deviation.clamp_min(1e-8)


def probe(low: torch.Tensor, high: torch.Tensor) -> dict[str, float]:
    """CPU means [B,32,64,64], [B,32,128,128] to held-out variance explained and scale."""
    train = len(low) * 3 // 4
    low_center, low_scale = per_channel(low[:train])
    high_center, high_scale = per_channel(high[:train])
    low = (low - low_center) / low_scale
    high = (high - high_center) / high_scale
    aligned = functional.interpolate(
        low[train:], scale_factor=2, mode="bilinear", align_corners=False
    )
    target = high[train:]
    correlation = functional.cosine_similarity(aligned.flatten(), target.flatten(), dim=0)
    design = functional.unfold(low, 3).transpose(1, 2).contiguous()
    response = (
        functional.pixel_unshuffle(high, 2)[:, :, 1:-1, 1:-1]
        .flatten(2)
        .transpose(1, 2)
        .contiguous()
    )
    x, y = design[:train].flatten(0, 1), response[:train].flatten(0, 1)
    normal = x.T @ x
    coef = torch.linalg.solve(normal + torch.eye(len(normal)) * len(x) * 1e-4, x.T @ y)
    test = response[train:]
    error = test - design[train:] @ coef
    variance = test.square().mean((0, 1))
    fraction = 1 - error.square().mean((0, 1)) / variance
    per_band = fraction.reshape(32, 4).mean(1)

    def covariance(values: torch.Tensor) -> torch.Tensor:
        """Centered latent sample covariance from [B,32,H,W] to [32,32]."""
        flat = values.movedim(1, -1).reshape(-1, 32)
        return flat.T @ flat / len(flat)

    eigen, vectors = torch.linalg.eigh(covariance(high[:train]))
    whiten = vectors / eigen.clamp_min(1e-5).sqrt()

    def energy(values: torch.Tensor) -> torch.Tensor:
        """Whitened total mean square of [B,N,32*4] to scalar."""
        return (values.view(-1, 32, 4).transpose(1, 2) @ whiten).square().mean()

    return dict(
        whitened_r2=float(1 - energy(error) / energy(test)),
        effective_rank=float(eigen.sum().square() / eigen.square().sum()),
        raw_scale_ratio=float(high_scale.max() / high_scale.min()),
        aligned_cosine=float(correlation),
        linear_r2=float(1 - error.square().mean() / test.square().mean()),
        median_channel_r2=float(per_band.median()),
        best_channel_r2=float(per_band.max()),
        worst_channel_r2=float(per_band.min()),
    )


def shifts(model: nn.Module, images: torch.Tensor) -> dict[str, float]:
    """CPU RGB [B,3,1024,1024] in [0,1] to standardized drift for translated center crops."""

    def crop(offset: int) -> torch.Tensor:
        """CPU posterior mean [B,32,24,24] from a shifted 256 px crop, trimmed by four cells."""
        return encode(model, images[:, :, 384:640, 384 + offset : 640 + offset])[
            :, :, 4:-4, 4:-4
        ].float()

    reference = crop(0)
    _, scale = per_channel(reference)
    result = {}
    for shift in (1, 4, 8):
        other = crop(shift)
        drift = (reference - other) / scale
        result[f"shift_{shift}"] = float(drift.square().mean().sqrt())
        if shift == 8:
            result["realigned_8"] = float(
                ((reference[:, :, :, 1:] - other[:, :, :, :-1]) / scale).square().mean().sqrt()
            )
    return result


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--shift-count", type=int, default=16)
    args = parser.parse_args()
    indices = torch.linspace(0, 999, args.count).round().long()
    cache = np.load(BENCHMARK_CACHE_DIRECTORY / SET / "rgb.npy", mmap_mode="r")
    images = torch.from_numpy(cache[indices.numpy()]).permute(0, 3, 1, 2).float() / 255
    destination = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae"
    destination.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        model = load_model(name)
        if args.device == "cuda":
            model = model.cuda()
            if name in ("flux2", "kvae"):
                model.model.bfloat16()
            else:
                model.bfloat16()

        def process(value: torch.Tensor) -> torch.Tensor:
            """Map RGB [B,3,H,W] in [0,1] to CPU float32 means [B,32,H/8,W/8]."""
            return encode(model, value.to(device=args.device)).float().cpu()

        if name == "flux2":
            low, high = [
                torch.load(
                    BENCHMARK_DATA_DIRECTORY / SET / file,
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )[indices].float()
                for file in ("latents.pt", "latents_hr.pt")
            ]
        else:
            low = process((functional.avg_pool2d((images * 255).round(), 2) + 0.5).floor() / 255)
            high = process(images)
        result = probe(low, high)
        if args.shift_count:
            result.update(
                shifts(
                    model,
                    images[: args.shift_count].to(device=args.device),
                )
            )
        if name == "flux2":
            original = high * model.std.float().cpu().reshape(1, 32, 2, 2).repeat(
                1, 1, 64, 64
            ) + model.mean.float().cpu().reshape(1, 32, 2, 2).repeat(1, 1, 64, 64)
        elif name == "kvae":
            original = high * model.std[:, :, 0].float().cpu() + model.mean[:, :, 0].float().cpu()
        else:
            original = high
        train = len(high) * 3 // 4
        scales = per_channel(original[:train])[1].flatten()
        result["unscaled_std_ratio"] = float(scales.max() / scales.min())
        result["channel_stds"] = scales.tolist()
        print(name, {k: round(v, 5) for k, v in result.items() if isinstance(v, float)}, flush=True)
        (destination / f"probe_{name}_{args.count}_{args.device}.json").write_text(
            json.dumps(result, indent=2)
        )


if __name__ == "__main__":
    main()
