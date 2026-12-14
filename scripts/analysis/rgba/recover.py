"""Translate a held-out DiT velocity error into residual opacity and composite errors."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from probe import ROOT, decode, encode, identity, source, vae_for

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from compare import ACCENT, BACKGROUND, DESTINATION, INK, MUTED, font
from compare import composite as render
from flow import SECONDS, UPDATES, model_for, noise_like, pack, unpack
from robustness import spatial
from scores import CLASSES, DATASET, composite
from transparent import zones

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "recovery"
RATIOS = (0.10, 0.25, 1.0)


def scores(
    reference: torch.Tensor, original: torch.Tensor, modified: torch.Tensor, labels: torch.Tensor
) -> dict:
    """Compare [N,H,W,4] CUDA byte RGBA to the source and to the clean decode for [N] classes."""
    a = reference[:, None, :, :, 3].float() / 255
    h = modified[:, None, :, :, 3].float() / 255
    b = original[:, None, :, :, 3].float() / 255
    change = h - b
    mask = zones(a)
    err = (h - a).abs()

    def per_view(delta: torch.Tensor, zone: torch.Tensor) -> torch.Tensor:
        """Mean [N,1,H,W] error on a boolean mask to [N] with missing values for empty masks."""
        return (delta * zone).sum((1, 2, 3)) / zone.sum((1, 2, 3))

    native = labels != 4
    stats = dict(
        alpha_mae=err.mean((1, 2, 3)),
        edge_mae=per_view(err, mask["edge"]),
        alpha_change=change.abs().mean((1, 2, 3)),
        edge_change=per_view(change.abs(), mask["edge"]),
        leakage=per_view(h, mask["empty"]),
        shift=change.mean((1, 2, 3)),
    )
    results = {}
    for k, selected in [("native", native)] + [(tag, labels == i) for i, tag in enumerate(CLASSES)]:
        results[k] = {
            name: float(value[selected].nanmean())
            for name, value in stats.items()
            if value[selected].isfinite().any()
        }
    after = composite(modified[native]).float() / 255
    target = composite(reference[native]).float() / 255
    before = composite(original[native]).float() / 255
    results["native"].update(
        composite_rms=float((after - target).square().mean().sqrt()),
        composite_change=float((after - before).square().mean().sqrt()),
        composite_mae=float((after - target).abs().mean()),
        alpha_grid=spatial(change[native])["boundary"],
        premul_grid=spatial(after[:, 0] - before[:, 0])["boundary"],
    )
    return results


def sheet(bank: dict[str, torch.Tensor], labels: torch.Tensor, tag: str) -> None:
    """Display matched crops and estimated coverage from [N,128,128,4] RGBA bytes."""
    steps = list(bank.keys())
    examples = [int((labels.cpu() == i).nonzero().flatten()[1]) for i in range(len(CLASSES))]
    size = 128
    canvas = Image.new("RGB", (143 + len(steps) * 258, 163 + len(examples) * 144), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 16), "AR10   /   One denoising step   /   " + tag, font=font(25, True), fill=INK)
    draw.text(
        (25, 58),
        "The same held-out layers before and after one class-conditional DiT correction. Each pair shows color and opacity.",
        font=font(16),
        fill=MUTED,
    )
    for row, i in enumerate(examples):
        y = 131 + row * 144
        draw.text((15, y + 50), CLASSES[row].title(), font=font(17, True), fill=INK)
        for col, name in enumerate(steps):
            image = bank[name][i].cpu().numpy()
            x = 120 + col * 258
            if row == 0:
                draw.text((x, 96), name, font=font(17, True), fill=ACCENT)
            if row != 4:
                canvas.paste(Image.fromarray(render(image, "chroma")), (x, y))
            else:
                canvas.paste(Image.fromarray(image[..., :3]), (x, y))
            canvas.paste(Image.fromarray(image[..., 3]), (x + size, y))
    folder = DESTINATION / "recovery"
    folder.mkdir(exist_ok=True, parents=True)
    canvas.save(folder / (tag + ".png"))


@torch.inference_mode()
def measure(name: str, seed: int, seconds: int, updates: int, point: str) -> dict:
    suffix = name
    if (seconds, updates) != (SECONDS, UPDATES):
        suffix += f"-{seconds}s-{updates}u"
    tag = f"{suffix}-{seed}-{point}"
    folder = ROOT / "layers" / str(seed) / suffix
    report = json.loads((folder / "metrics.json").read_text())
    weights = folder / report["training"]["points"][point]["ema_file"]
    vae, digest = vae_for(name)
    assert report["weights"] == digest and report["task"] == "layers" and not report["smoke"]
    meta = report["data"]
    images, labels = source(BENCHMARK_DATA_DIRECTORY / DATASET, False)
    assert identity(BENCHMARK_DATA_DIRECTORY / DATASET / "manifest.json") == meta["test_sha256"]
    width = meta["channels"]
    means = encode(vae, images, width)
    scale = torch.tensor(meta["scale"], device="cuda")[None, :, None, None]
    center = torch.tensor(meta["center"], device="cuda")[None, :, None, None]
    indices = torch.randperm(len(labels), generator=torch.Generator().manual_seed(411))[
        :1024
    ].cuda()
    target = torch.from_numpy(images[indices.cpu().numpy()]).cuda()
    labels = labels[indices]
    clean = pack((means - center) / scale).bfloat16()[indices].float()
    generator = torch.Generator(device="cuda").manual_seed(412)
    extension = torch.Generator(device="cuda").manual_seed(449)
    tail = torch.Generator(device="cuda").manual_seed(485) if width > 48 else None
    noise, shared = noise_like(len(indices), 4 * width, generator, extension, tail)
    model = model_for(4 * width, seed)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.cuda().eval()

    def reconstruct(tokens: torch.Tensor) -> torch.Tensor:
        """Standardized [N,64,4*C] model tokens to [N,128,128,4] byte RGBA."""
        return decode(vae, unpack(tokens) * scale + center, None).cuda()

    base = reconstruct(clean)
    record = dict(
        name=name,
        seed=seed,
        weights=digest,
        checkpoint=identity(weights),
        task=report["task"],
        selection=indices.cpu().tolist(),
        trunk=report["training"]["trunk"],
        steps=report["training"]["points"][point]["steps"],
        width=width,
        noise=float(shared[0, 0, 0]),
        ratios={},
    )
    record["clean"] = scores(target, base, base, labels)
    bank = {"Original": target, "VAE": base}
    for ratio in RATIOS:
        sigma = ratio / (1 + ratio)
        mixed = clean.lerp(noise, sigma)
        with torch.autocast("cuda", torch.bfloat16):
            velocity = torch.cat(
                [
                    model(x, torch.full((len(x),), sigma, device="cuda"), y)
                    for x, y in zip(mixed.split(128), labels.split(128), strict=True)
                ]
            )
        loss = (velocity - (noise - clean)).square().mean((0, 1))
        if str(sigma) in report["results"][point]["denoising"]:
            expected = report["results"][point]["denoising"][str(sigma)]
            np.testing.assert_allclose(
                [float(loss.mean()), float(loss[:128].mean())],
                [expected["all"], expected["first32"]],
                atol=2e-6,
                rtol=0,
            )
        estimate = mixed - sigma * velocity
        raw = clean + noise * ratio
        restored = reconstruct(estimate)
        noisy = reconstruct(raw)
        output = dict(
            sigma=sigma,
            mse=float(loss.mean()),
            observed=scores(target, base, noisy, labels),
            restored=scores(target, base, restored, labels),
        )
        for key, section in (
            ("codes", slice(None)),
            ("first", slice(0, 128)),
            ("extra", slice(128, None)),
        ):
            if key == "extra" and width <= 32:
                continue
            relative = (estimate - clean)[:, :, section].square().mean() / (raw - clean)[
                :, :, section
            ].square().mean()
            output[key] = float(relative.sqrt())
        record["ratios"][str(ratio)] = output
        if ratio < 1:
            bank[f"Noise {ratio:.0%}"] = noisy
            bank[f"Corrected {ratio:.0%}"] = restored
    sheet(bank, labels, tag)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (tag + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--seconds", type=int, default=SECONDS)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--point", choices=("matched", "timed"), default="matched")
    args = parser.parse_args()
    for name in args.names:
        report = measure(name, args.seed, args.seconds, args.updates, args.point)
        for ratio, values in report["ratios"].items():
            print(
                name,
                ratio,
                "codes first, extra, alpha and composite displacement before/after, total composite rms",
                round(values["first"], 4),
                round(values.get("extra", 0), 4),
                *[
                    round(values[key]["native"][metric], 5)
                    for metric in ("alpha_change", "composite_change", "composite_rms")
                    for key in ("observed", "restored")
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
