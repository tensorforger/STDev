"""Evaluate the complete local VAE on standard Axis v1 1k and held-out straight RGBA layers."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    BENCHMARK_OUTPUTS_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
    research_run_directory,
)

sys.path.insert(0, str(Path(__file__).parent))
import transparent
from interface import Autoencoder, LocalKVAE

REFERENCES = BENCHMARK_OUTPUTS_DIRECTORY / "ar10_rgba"


class ColorOnly(Autoencoder):
    """0133 or the initial local conversion with a constant opacity plane."""

    latent_channels = 32

    def __init__(self, finished: bool) -> None:
        super().__init__()
        self.rgb = LocalKVAE(pretrained=not finished)
        if finished:
            checkpoint = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
            self.rgb.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B,4,H,W] in [-1,1] to two [B,32,H/8,W/8] parameters ignoring alpha."""
        return self.rgb.posterior(image[:, :3].contiguous(memory_format=torch.channels_last))

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,32,h,w] codes to [B,4,8h,8w] RGB and a constant one on the [-1,1] scale."""
        rgb = self.rgb.reconstruct(latents)
        return torch.cat((rgb, torch.ones_like(rgb[:, :1])), 1)


def reference(name: str) -> nn.Module:
    if name == "ming":
        from stdev.vaes.ming_image_vae import MingImageVAE

        return MingImageVAE(
            str(MODELS_DIRECTORY / "Ming-Image-0.2-Design" / "vae"), dtype=torch.bfloat16
        ).eval()
    return (
        ColorOnly(name != "conversion")
        .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        .eval()
    )


class Opaque(nn.Module):
    """Pass all color channels through the standard evaluator and record opacity in parallel."""

    def __init__(self, model: nn.Module, record: bool) -> None:
        super().__init__()
        self.model = model
        self.record = record
        self.measurements = []

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """[B,3,H,W] in [0,1] to [B,C,1,H/8,W/8] codes at full opacity."""
        if self.record:
            self.original = pixels
        return self.model.encode(
            torch.cat((pixels, torch.ones_like(pixels[:, :1])), dim=1).contiguous(
                memory_format=torch.channels_last
            )
        )

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,C,1,h,w] to straight RGB [B,3,8h,8w] in [0,1] units."""
        result = self.model.decode(latents)
        if self.record:
            quantized = result.clamp(0, 1).mul(255).round().div(255)
            opacity = quantized[:, 3:]
            leak = 1 - opacity
            fields = [
                leak.mean((1, 2, 3)),
                leak.amax((1, 2, 3)),
                (opacity < 0.99).float().mean((1, 2, 3)),
            ]
            for value in (0.0, 1.0):
                render = (quantized[:, :3] * opacity + value * leak).mul(255).round() / 255
                mse = (render - self.original).square().mean((1, 2, 3))
                fields.append(-10 * mse.clamp_min(1e-12).log10())
            self.measurements.append(torch.stack(fields, 1).cpu())
        return result[:, :3]


def evaluate_axis(model: nn.Module, directory: Path, smoke: bool) -> dict:
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/benchmarks"))
    import vae_roundtrip as standard

    names = json.loads((standard.DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"]
    assert names == [f"{i:04d}" for i in range(1000)]
    if smoke:
        names = names[: standard.SMOKE_NUM_SAMPLES]

    class GroundTruth(standard.GroundTruthSet):
        pixels = np.load(standard.STATISTICS_DIRECTORY / "rgb.npy", mmap_mode="r")

        def load_pixels(self, names: list[str]) -> torch.Tensor:
            """[B,3,1024,1024] CUDA float RGB in [0,1] from a byte-exact mirror of Axis v1."""
            return (
                torch.from_numpy(self.pixels[[int(name) for name in names]])
                .cuda()
                .permute(0, 3, 1, 2)
                .float()
                / 255.0
            )

    truth = GroundTruth(standard.DATASET_DIRECTORY / "ground_truth", names)
    wrapper = Opaque(model, True)
    with tempfile.TemporaryDirectory() as temporary:
        quality, details = standard.evaluate_roundtrip(
            wrapper,
            truth,
            Path(temporary) if smoke else standard.STATISTICS_DIRECTORY,
            None if smoke else directory / "images",
        )
    values = torch.cat(wrapper.measurements).numpy()
    assert values.shape == (len(names), 5) and np.isfinite(values).all()
    fields = (
        "alpha_mae",
        "false_transparency",
        "fraction_alpha_below_99pct",
        "black_psnr",
        "white_psnr",
    )
    details.update(dict(zip(fields, values.T.tolist(), strict=True)))
    opacity = {key: float(np.mean(details[key])) for key in fields}
    opacity["worst_false_transparency"] = float(values[:, 1].max())
    (directory / "per_image.json").write_text(
        json.dumps(dict(**details, sample_names=names), allow_nan=False)
    )
    torch.cuda.empty_cache()
    torch.manual_seed(0)
    speed = standard.measure_speed(Opaque(model, False))
    return dict(quality=quality, opacity=opacity, speed=speed)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--reference", choices=["conversion", "0133", "oracle", "ming"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", default="model.pt")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    if args.reference:
        name = args.reference
        model = reference(name)
        directory = REFERENCES / f"reference_{name}"
        weights = "raw"
    else:
        experiment = load_run(args.run)
        name = experiment.get_name()
        model = experiment.load(args.smoke, checkpoint=args.checkpoint)
        directory = experiment.directory(args.smoke) / (
            "benchmark"
            if args.checkpoint == "model.pt"
            else "benchmark_" + Path(args.checkpoint).stem
        )
        with (experiment.directory(args.smoke) / "checkpoints" / args.checkpoint).open(
            "rb"
        ) as stream:
            weights = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.smoke and args.reference:
        directory = directory / "smoke"
    if args.paired:
        directory = directory / "paired"
    directory.mkdir(exist_ok=True, parents=True)
    metrics = dict(
        settings=dict(
            vae=name,
            weights=weights,
            dtype="bf16",
            hff=None,
            sampler="posterior mean",
            axis=0 if args.paired else 16 if args.smoke else 1000,
            transparent=transparent.DIGEST,
        ),
        parameters=sum(p.numel() for p in model.parameters()),
        channels=model.latent_channels,
    )
    metrics["rgba"] = transparent.evaluate(
        model, directory, args.smoke, name == "oracle", args.paired
    )
    print("native", metrics["rgba"]["metrics"]["native"], flush=True)
    (directory / "transparent.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    if not args.paired:
        torch.cuda.empty_cache()
        metrics.update(evaluate_axis(model, directory, args.smoke))
        assert all(map(math.isfinite, metrics["quality"].values()))
        print("Axis", metrics["quality"], metrics["opacity"], metrics["speed"], flush=True)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
