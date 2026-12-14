"""Quantify periodic noise sensitivity independently on Axis and illustrate it with CPU decodes."""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, ROOT, verify
from distill_panels import ACCENT, INK, NAMES, TEXT, label, page, save
from distill_response import ARCHIVE, BATCH
from noise import decode, model_for
from response_controls import digest, read, write_json
from seams import gradient_profile

DEST = ROOT / "axis_jitter"
SEED = 390014


def data(start: int, identity: dict) -> dict:
    path = ARCHIVE / f"{start:03d}.pt"
    assert identity["files"][path.name] == digest(path)
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def perturbations(identity: dict) -> torch.Tensor:
    """Return one FP32 Gaussian change [128,32,128,128] at 10% of each channel's calibration SD."""
    path = ARCHIVE / "noise.pt"
    assert identity["files"][path.name] == digest(path)
    level = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["levels"]
    assert level.shape == (1, 32, 1, 1) and len(identity["rows"]) == 128
    return (
        torch.randn(128, 32, 128, 128, generator=torch.Generator().manual_seed(SEED)) * level * 0.1
    )


def ratios(energy: torch.Tensor) -> dict:
    """Pool [N,P] nonnegative phase energies in byte units², phase zero is the cell boundary."""
    values = energy.double()
    phases = values.mean(0).sqrt()
    ratio = phases[0] / phases[1:].square().mean().sqrt()
    omitted = values.sum(0) - values
    replicates = (omitted[:, 0] / omitted[:, 1:].mean(1)).sqrt()
    error = replicates.std(unbiased=False) * (len(values) - 1) ** 0.5
    return dict(ratio=float(ratio), se=float(error), rms=phases.tolist(), energy=values.tolist())


@torch.no_grad()
def measure(name: str, smoke: bool) -> None:
    evidence = verify(name)
    identity = read(ARCHIVE / "manifest.json")
    assert identity["teacher"] == verify(BASE)
    jitter = perturbations(identity)
    model = model_for(name, "cuda").eval().requires_grad_(False)
    profiles = {}
    for i in range(0, BATCH if smoke else 128, BATCH):
        record = data(i, identity)
        clean_codes = record["raw"]["clean"]
        generated_codes = record["raw"]["full"]
        clean = decode(model, clean_codes.cuda())
        changed = decode(model, (clean_codes + jitter[i : i + BATCH]).cuda())
        generated = decode(model, generated_codes.cuda())
        if name == BASE:
            for field, value in (("clean", clean), ("full", generated)):
                torch.testing.assert_close(value.cpu(), record["images"][field], rtol=0, atol=0)
        for key, image in (
            ("jitter", changed - clean),
            ("steppe", generated - clean),
            ("output", generated),
            ("clean", clean),
        ):
            assert image.shape == (BATCH, 3, 1024, 1024) and torch.isfinite(image).all()
            for scale, period in ((1, 8), (4, 2)):
                scaled = image if scale == 1 else functional.avg_pool2d(image, scale)
                scores = gradient_profile(scaled, period)
                profiles.setdefault(key + "_" + str(period), []).append(scores.cpu())
    values = {key: ratios(torch.cat(rows)) for key, rows in profiles.items()}
    print(name, {k: round(r["ratio"], 4) for k, r in values.items()}, flush=True)
    if not smoke:
        write_json(
            DEST / (name + ".json"),
            dict(name=name, seed=SEED, indices=identity["rows"], weights=evidence, results=values),
        )


def tile(image: torch.Tensor) -> Image.Image:
    """Convert one [3,256,256] floating RGB crop on the unit scale to bytes with clipping."""
    assert image.shape == (3, 256, 256)
    return Image.fromarray(image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy())


@torch.no_grad()
def render(names: list[str], index: int, tag: str) -> None:
    identity = read(ARCHIVE / "manifest.json")
    assert 0 <= index < len(identity["rows"])
    jitter = perturbations(identity)[index : index + 1]
    batch = data(index // BATCH * BATCH, identity)["raw"]
    codes = batch["clean"][index % BATCH : index % BATCH + 1]
    steppe = batch["full"][index % BATCH : index % BATCH + 1]
    inputs = torch.cat((codes, codes + jitter, steppe)).contiguous(
        memory_format=torch.channels_last
    )
    height = 260 + len(names) * 279
    canvas, draw = page(
        1634,
        height,
        f"One code, different renderers   /   Axis {identity['rows'][index]:04d}",
        "CPU FP32 decodes of full 1024² images   /   Same 0133 code and noise draw   /   Center crops at native scale   /   Gray marks zero change",
    )
    for x, title in enumerate(
        ["Clean", "10% noise", "Noise change ×12", "Steppe 2×", "Steppe change ×4"]
    ):
        label(draw, 383 + x * 274, 148, title, 21, True, TEXT, "mm")
    for i, name in enumerate(names):
        model = model_for(name, "cpu").eval().requires_grad_(False)
        rgb = decode(model, inputs)
        assert rgb.shape == (3, 3, 1024, 1024) and rgb.isfinite().all()
        clean, changed, generated = rgb[:, :, 384:640, 384:640]
        y = 184 + 279 * i
        label(draw, 36, y + 89, name, 25, True, ACCENT if name == BASE else INK)
        label(draw, 36, y + 132, NAMES[name], 18, False, TEXT)
        for x, item in enumerate(
            (clean, changed, 0.5 + 12 * (changed - clean), generated, 0.5 + 4 * (generated - clean))
        ):
            canvas.paste(tile(item), (255 + 274 * x, y))
        print(name, flush=True)
        del model
    label(
        draw,
        38,
        height - 41,
        "Both changes are relative to the same row’s clean image. White noise uses the individual channel scales. Steppe uses its final 30-step prediction.",
        18,
        False,
        TEXT,
    )
    save(canvas, tag + f"-jitter-{identity['rows'][index]:04d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=list(NAMES))
    parser.add_argument("--render", type=int)
    parser.add_argument("--tag", default="decoder")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.render is None:
        for name in args.models:
            measure(name, args.smoke)
    else:
        render(args.models, args.render, args.tag)
