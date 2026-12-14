"""Audit what happens if a consumer samples the learned posterior instead of taking its mean."""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from frozen_curve import ROWS, payload, photos
from response_controls import BASE, ROOT, START, TRIALS, digest, load, weights, write_json
from response_trajectory import render


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Imagewise dB [B] between equal [B,3,256,256] RGB tensors on [0,1] after 8-bit rounding."""
    return (
        -10
        * ((a.mul(255).round() - b.mul(255).round()) / 255)
        .square()
        .mean((1, 2, 3))
        .clamp_min(1e-12)
        .log10()
    )


@torch.inference_mode()
def main() -> None:
    assert not torch.cuda.is_available()
    images = photos()[:, 384:640, 384:640].permute(0, 3, 1, 2).float() / 255
    noise = torch.randn((len(images), 32, 32, 32), generator=torch.Generator().manual_seed(3733))
    baseline = None
    records = {}
    visuals = {}
    for name in (BASE, START, *TRIALS):
        started = time.monotonic()
        model = load(name)
        mean, logvar = [
            torch.cat(items)
            for items in zip(*(model.posterior(x * 2 - 1) for x in images.split(2)), strict=True)
        ]
        sigma = logvar.mul(0.5).exp()
        spread = mean.std((0, 2, 3), keepdim=True)
        if baseline is None:
            baseline = mean, sigma
        old, original = baseline
        if name in (START, "0144"):
            torch.testing.assert_close(mean, old)
            torch.testing.assert_close(sigma, original)
        relative = sigma / spread
        record = dict(
            weights=digest(weights(name)),
            mean_rms=float(mean.square().mean().sqrt()),
            kl_mean=float(0.5 * mean.square().mean()),
            kl_variance=float(0.5 * (logvar.exp() - logvar - 1).mean()),
            sigma_rms=float(sigma.square().mean().sqrt()),
            sigma_channel_median=float(relative.median()),
            sigma_channel_rms=float(relative.square().mean().sqrt()),
            drift=float(((mean - old) / spread).square().mean().sqrt()),
        )
        recon = {}
        visuals[name] = {}
        for key, z in (
            ("means", mean),
            ("samples", mean + noise * sigma),
            ("reference_sigma", mean + noise * original),
        ):
            if key == "reference_sigma" and torch.equal(sigma, original):
                decoded = recon["samples"]
            else:
                decoded = torch.cat([render(model, x) for x in z.split(2)])
            recon[key] = decoded
            record[key] = float(psnr(decoded, images).mean())
            record[key + "_photos"] = psnr(decoded, images).tolist()
            visuals[name][key] = decoded[:4].mul(255).round().byte().contiguous().clone()
        record["sample_vs_clean"] = float(psnr(recon["samples"], recon["means"]).mean())
        records[name] = record
        print(
            name,
            *(
                round(record[k], 5)
                for k in (
                    "kl_mean",
                    "kl_variance",
                    "sigma_rms",
                    "sigma_channel_median",
                    "sigma_channel_rms",
                    "means",
                    "samples",
                    "reference_sigma",
                    "sample_vs_clean",
                )
            ),
            round(time.monotonic() - started, 1),
            flush=True,
        )
    write_json(
        ROOT / "posterior.json", dict(records=records, rows=ROWS, noise=payload(noise), seed=3733)
    )
    torch.save(visuals, ROOT / "posterior_examples.pt")


if __name__ == "__main__":
    main()
