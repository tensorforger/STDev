"""Short paired encoder-release probe with a matched decoder continuation on each fixed starting point."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import write_json
from frozen_context import difference, replace_border, rms
from frozen_curve import ROOT, ROWS, checkpoint, payload, photos, verify

OUTPUT = ROOT / "adaptation"
UPDATES = 256
DECODER_RATE = 5e-5
ENCODER_RATE = 5e-6


def schedule() -> np.ndarray:
    """One full photograph and four independent 64-pixel-aligned 256² regions per update."""
    rng = np.random.default_rng(4130)
    samples = rng.permutation(8192)[:UPDATES]
    corners = rng.integers(13, size=(UPDATES, 8)) * 64
    return np.column_stack((samples, corners))


def regions(x: torch.Tensor, row: np.ndarray, scale: int) -> torch.Tensor:
    """Four RGB or latent crops of [1,C,1024/scale,1024/scale] in channels-last layout."""
    side = 256 // scale
    result = [
        x[..., y : y + side, x0 : x0 + side] for y, x0 in (row[1:].reshape(4, 2) // scale).tolist()
    ]
    return torch.cat(result).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def measure(model: nn.Module, original: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Evaluate original [N,3,1024,1024] RGB images on [0,1] and their remote frame swaps. Return raw [N,32,128,128] means and metrics."""
    model.eval()
    changed = replace_border(original, 128)

    def predict(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RGB [N,3,1024,1024] floats on [0,1] to raw codes and clipped float RGB in byte units."""
        codes = []
        decodes = []
        for rgb in images.split(1):
            mean = model.posterior((rgb * 2 - 1).bfloat16())[0].float()
            restored = model.reconstruct(mean.bfloat16()).float().add(1).mul(0.5).clamp(0, 1)
            codes.append(mean)
            decodes.append(restored * 255)
        return torch.cat(codes), torch.cat(decodes)

    raw, decoded = predict(original)
    z, output = predict(changed)
    delta = decoded.round() - original * 255
    psnr = -10 * (delta / 255).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    stats = dict(
        psnr=float(psnr.mean()),
        per_photo=psnr.tolist(),
        pooled32_rms=rms(functional.avg_pool2d(delta, 32)),
        remote_rgb=difference(output - decoded)["rms"],
        remote_code=rms((raw - z)[..., 56:72, 56:72]),
    )
    return raw, stats


def probe(name: str, tune: bool, smoke: bool) -> None:
    torch.manual_seed(0)
    identity = verify(name)
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    module = sys.modules[type(run).__module__]
    model = run.build()
    model.load_state_dict(
        torch.load(checkpoint(name, 30), weights_only=True, map_location="cpu", mmap=True)
    )
    enc_initial = module.signature(model.encoder)
    dec_initial = module.signature(model.decoder)
    model.encoder.requires_grad_(tune)
    model.cuda()
    model.decoder.to(memory_format=torch.channels_last)
    if name == "0141":
        model.encoder.to(memory_format=torch.channels_last)
    images = photos()[: (2 if smoke else len(ROWS))]
    validation = images.permute(0, 3, 1, 2).cuda().float() / 255
    source, before = measure(run.load(False), validation)
    perceptual = (
        _LPIPS(net="vgg")
        .eval()
        .requires_grad_(False)
        .to(device="cuda", memory_format=torch.channels_last)
    )
    groups = [dict(params=model.decoder.parameters(), lr=DECODER_RATE)]
    if tune:
        groups.append(dict(params=model.encoder.parameters(), lr=ENCODER_RATE))
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    root = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
    shards = [np.load(p, mmap_mode="r") for p in sorted(root.glob("*.npy"))]
    ends = np.cumsum([len(x) for x in shards])
    rows = schedule()[: (2 if smoke else UPDATES)]
    samples_hash = hashlib.sha256()
    start = time.monotonic()
    history = []
    for step, row in enumerate(rows):
        index = int(row[0])
        which = ends.searchsorted(index, side="right")
        photo = shards[which][index - (ends[which - 1] if which else 0)].copy()
        samples_hash.update(photo)
        image = torch.from_numpy(photo).cuda().permute(2, 0, 1)[None].float().div(127.5).sub(1)
        target = regions(image, row, 1)
        factor = min(1.0, (step + 1) / 16, max(0.05, 2 * (len(rows) - step) / len(rows)))
        for group, rate in zip(optimizer.param_groups, [DECODER_RATE, ENCODER_RATE]):
            group["lr"] = rate * factor
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            mean, logvar = model.posterior(image.bfloat16())
            estimate = model.reconstruct(regions(mean, row, 8)).float()
            l1 = (estimate - target).abs().mean()
            distance = module.distance_vgg(perceptual, estimate, target)
            kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
            loss = l1 + 0.25 * distance + 0.0001 * kl
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
        encoder_gradient = (
            nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
            if tune
            else loss.new_zeros(())
        )
        optimizer.step()
        if step in (0, 1, 63, 127, 191, len(rows) - 1):
            metrics = torch.stack((loss, l1, distance, kl, gradient, encoder_gradient)).detach()
            assert metrics.isfinite().all() and (not tune or encoder_gradient.item() > 0)
            history.append(
                dict(step=step + 1, values=metrics.tolist(), elapsed=time.monotonic() - start)
            )
            print(name, tune, history[-1], flush=True)
    elapsed = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated() / 1e9
    enc_changed = module.signature(model.encoder) != enc_initial
    assert enc_changed == tune and module.signature(model.decoder) != dec_initial
    folder = OUTPUT / name / ("joint" if tune else "decoder")
    if not smoke:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), folder / "probe.pt")
    del optimizer
    model.zero_grad(set_to_none=True)
    model.encoder.bfloat16()
    model.decoder.bfloat16()
    updated, after = measure(model, validation)
    if not tune:
        torch.testing.assert_close(updated, source, atol=0, rtol=0)
    relative = float(
        (((updated - source) / source.std((0, 2, 3), keepdim=True)).square().mean()).sqrt()
    )
    record = dict(
        name=name,
        tune=tune,
        initial=identity,
        encoder=enc_initial,
        decoder=dec_initial,
        steps=len(rows),
        seconds=elapsed,
        peak_gb=peak,
        history=history,
        schedule=hashlib.sha256(rows).hexdigest(),
        decoder_lr=DECODER_RATE,
        encoder_lr=ENCODER_RATE if tune else 0,
        rgb=samples_hash.hexdigest(),
        baseline_codes=payload(source.cpu()),
        before=before,
        after=after,
        drift=relative,
    )
    if not smoke:
        write_json(folder / "metrics.json", record)
    print(
        name,
        tune,
        "seconds",
        elapsed,
        "peak",
        peak,
        "PSNR",
        before["psnr"],
        after["psnr"],
        "drift",
        relative,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("0140", "0141"))
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    probe(args.name, args.joint, args.smoke)


if __name__ == "__main__":
    main()
