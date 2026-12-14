"""Evaluate the restored variance projection with matched posterior samples on all Axis photos."""

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from frozen_adaptation_axis import PairedGroundTruth, get_vae, read, standard
from response_controls import BASE, ROOT, TRIALS, digest, directory, weights, write_json
from response_variance import restore_variance

SEED = 3733


class SampledEncoder(torch.nn.Module):
    """Keep the original weights for paired measurements while sampling a private copy."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.native = get_vae(name).eval().requires_grad_(False)
        self.model = copy.deepcopy(self.native)
        restore_variance(self.model, get_vae(BASE))
        self.unchanged = name == TRIALS[0]
        self.generator = torch.Generator(device="cuda").manual_seed(SEED)
        self.psnr = {"mean": [], "native": []}

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Map [B,3,1024,1024] RGB floats on [0,1] to [B,32,1,128,128] raw samples."""
        clean = pixels.mul(2).sub(1).to(self.model.encoder.conv_in.weight.dtype)
        mean, original = self.native.posterior(clean)
        restored_mean, repaired = self.model.posterior(clean)
        assert torch.equal(mean, restored_mean)
        assert torch.equal(original, repaired) == self.unchanged
        noise = torch.randn(mean.shape, device=mean.device, generator=self.generator)
        for key, z in (("mean", mean), ("native", mean + original.mul(0.5).exp() * noise)):
            image = self.native.decode(z.unsqueeze(2)).clamp(0, 1).mul(255).round().div(255)
            mse = (image.double() - pixels.double()).square().mean((1, 2, 3))
            self.psnr[key].extend((-10 * mse.log10()).tolist())
        return (restored_mean + repaired.mul(0.5).exp() * noise).unsqueeze(2)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode raw [B,32,1,128,128] samples to unclipped [B,3,1024,1024] RGB on the unit scale."""
        return self.model.decode(latents)


@torch.no_grad()
def benchmark(name: str, smoke: bool, frozen_decoder: bool) -> None:
    start = time.monotonic()
    control = ROOT / "frozen_decoder" / name if frozen_decoder else directory(name) / "benchmark"
    original = read(control / "per_image.json")
    names = read(standard.DATASET_DIRECTORY / "manifest.json")["sample_names"]
    assert names == [f"{i:04d}" for i in range(1000)]
    model = SampledEncoder(name)
    if frozen_decoder:
        assert name in TRIALS[1:]
        head = weights(name).with_name("model_restored_variance.pt")
        assert digest(head) == read(ROOT / "sampling" / f"restored_{name}.json")["sha256"]
        restored = torch.load(head, map_location="cpu", weights_only=True, mmap=True)
        for key, value in model.model.state_dict().items():
            assert torch.equal(restored[key].to(device=value.device, dtype=value.dtype), value)
        model.native.decoder = model.model.decoder = (
            get_vae(TRIALS[0]).decoder.eval().requires_grad_(False)
        )
    source = PairedGroundTruth(standard.DATASET_DIRECTORY / "ground_truth", names)
    if smoke:
        pixels = source.load_pixels(names[: standard.BATCH_SIZE])
        image = model.decode(model.encode(pixels))
        assert torch.isfinite(image).all() and image.shape == pixels.shape
        np.testing.assert_allclose(
            model.psnr["mean"], original["psnr"][: len(image)], atol=1e-6, rtol=0
        )
        print(name, "check", model.psnr, flush=True)
        return
    quality, per_image = standard.evaluate_roundtrip(
        model, source, standard.STATISTICS_DIRECTORY, None
    )
    assert all(map(math.isfinite, quality.values()))
    np.testing.assert_allclose(model.psnr["mean"], original["psnr"], atol=1e-6, rtol=0)
    if model.unchanged:
        np.testing.assert_allclose(model.psnr["native"], per_image["psnr"], atol=1e-6, rtol=0)
    summary = {k: float(np.mean(v)) for k, v in model.psnr.items()}
    difference = np.array(per_image["psnr"]) - model.psnr["mean"]
    summary.update(
        sample_minus_mean=float(difference.mean()),
        se=float(difference.std(ddof=1) / math.sqrt(len(names))),
    )
    record = dict(
        name=name,
        weights=digest(weights(name)),
        source=digest(weights(BASE)),
        sampler="restored variance posterior",
        hff=None,
        dtype="torch.bfloat16",
        seed=SEED,
        batch=standard.BATCH_SIZE,
        names=names,
        quality=quality,
        comparisons=summary,
        per_image=per_image,
        psnr=model.psnr,
        seconds=time.monotonic() - start,
    )
    output_name = name
    if frozen_decoder:
        record.update(decoder=TRIALS[0], decoder_weights=digest(weights(TRIALS[0])))
        output_name = f"{name}_{TRIALS[0]}"
    write_json(ROOT / "sampling" / f"{output_name}.json", record)
    print(name, quality, summary, round(record["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=TRIALS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--frozen-decoder", action="store_true")
    args = parser.parse_args()
    benchmark(args.name, args.smoke, args.frozen_decoder)
