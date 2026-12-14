"""Evaluate the original variance projection on the tuned encoder features, entirely in memory."""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from frozen_curve import ROWS, payload, photos, read
from response_controls import BASE, ROOT, TRIALS, digest, load, weights, write_json
from response_posterior import psnr
from response_trajectory import render


def restore_variance(model: torch.nn.Module, source: torch.nn.Module) -> None:
    """Replace only the last 32 log variance outputs of a private in-memory encoder copy."""
    before = source.encoder.conv_out
    after = model.encoder.conv_out
    assert before.weight.shape == after.weight.shape == (64, 512, 3, 3)
    with torch.no_grad():
        after.weight[32:].copy_(before.weight[32:])
        after.bias[32:].copy_(before.bias[32:])


def encode(model: torch.nn.Module, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU [N,3,256,256] RGB on [0,1] to raw mean and log variance [N,32,32,32]."""
    mean, logvar = [
        torch.cat(items)
        for items in zip(*(model.posterior(x * 2 - 1) for x in pixels.split(2)), strict=True)
    ]
    return mean, logvar


@torch.inference_mode()
def main() -> None:
    assert not torch.cuda.is_available()
    images = photos()[:, 384:640, 384:640].permute(0, 3, 1, 2).float() / 255
    noise = torch.randn((len(images), 32, 32, 32), generator=torch.Generator().manual_seed(3733))
    baseline = read(ROOT / "posterior.json")
    assert baseline["rows"] == ROWS and baseline["noise"] == payload(noise)
    parent = load(BASE)
    _, reference = encode(parent, images)
    records = {}
    visuals = {}
    for name in TRIALS[1:]:
        start = time.monotonic()
        model = load(name)
        mean, native = encode(model, images)
        restore_variance(model, parent)
        current, repaired = encode(model, images)
        assert torch.equal(mean, current)
        std = mean.std((0, 2, 3), keepdim=True)
        record = dict(
            weights=digest(weights(name)),
            mean=payload(current),
            drift=float((native - reference).square().mean().sqrt()),
            repaired_drift=float((repaired - reference).square().mean().sqrt()),
        )
        for mode, logvar in (("native", native), ("restored", repaired)):
            sigma = logvar.mul(0.5).exp()
            sample = mean + sigma * noise
            output = torch.cat([render(model, x) for x in sample.split(2)])
            quality = psnr(output, images)
            record[mode] = dict(
                sigma_rms=float(sigma.square().mean().sqrt()),
                relative_rms=float((sigma / std).square().mean().sqrt()),
                kl=float(0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()),
                psnr=float(quality.mean()),
                by_photo=quality.tolist(),
            )
            if mode == "native":
                assert abs(float(quality.mean()) - baseline["records"][name]["samples"]) < 1e-4
            else:
                visuals[name] = output[:4].mul(255).round().byte().contiguous().clone()
        records[name] = record
        print(
            name,
            record["drift"],
            record["repaired_drift"],
            record["native"]["psnr"],
            record["restored"]["psnr"],
            record["restored"]["relative_rms"],
            record["restored"]["kl"],
            time.monotonic() - start,
            flush=True,
        )
    write_json(
        ROOT / "restore_variance.json",
        dict(records=records, weights=digest(weights(BASE)), rows=ROWS),
    )
    torch.save(visuals, ROOT / "restored_examples.pt")


if __name__ == "__main__":
    main()
