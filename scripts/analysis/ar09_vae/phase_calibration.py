"""Calibrate the decoder's auxiliary gradient at the 256² training shape using only 4KLSDB crops."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torchmetrics.functional.image.lpips import _LPIPS

sys.path.insert(0, str(Path(__file__).parent))
from decoder_pilot import SIGMA, penalty
from late_alignment import BASE, BATCH, INPUTS, STEPS
from late_phase import FOLDER, PhaseTrial, relative_penalty, write_json
from scratch_alignment import model_for, source
from teacher_context import training_images


def profile(delta: torch.Tensor, relative: bool = False) -> torch.Tensor:
    """Penalize above-average gradient RMS across phases on [4,3,256,256] perturbations in training units."""
    moments = []
    for field in (delta, delta.transpose(2, 3)):
        edges = field[:, :, 8:-8, 8:-8] - field[:, :, 8:-8, 7:-9]
        segments = edges.reshape(len(field), 3, 30, 8, 30, 8)
        moments.append(segments.square().mean((0, 1, 2, 3, 4)))
        moments.append(segments.mean(3).square().mean((0, 1, 2, 3)))
    strength = (torch.stack(moments) + 1e-10).sqrt()
    average = strength.mean(1, keepdim=True)
    target = average.detach()
    if relative:
        return (torch.relu(strength / average - 1).square() * target).mean()
    return (torch.relu(strength - target).square() / target).mean()


def norm(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Map all parameter gradients to their combined scalar Euclidean norm."""
    return torch.stack([x.square().sum() for x in tensors]).sum().sqrt()


def compare(gradients: tuple[torch.Tensor, ...], reference: tuple[torch.Tensor, ...]) -> dict:
    """Relative norm and cosine for two lists of corresponding parameter gradients."""
    length = norm(gradients)
    base = norm(reference)
    cosine = (
        torch.stack([(x * y).sum() for x, y in zip(gradients, reference, strict=True)]).sum()
        / length
        / base
    )
    assert torch.isfinite(cosine) and 0 < length and 0 < base
    return dict(
        relative=float(length / base),
        cosine=float(cosine),
        raw=float(length),
        reference=float(base),
    )


def check() -> None:
    rng = torch.Generator().manual_seed(7)
    noise = torch.randn((4, 3, 256, 256), generator=rng, dtype=torch.double)
    for x in (noise, noise.transpose(2, 3), torch.zeros_like(noise)):
        x = x.detach().requires_grad_()
        regular = profile(x)
        rows = []
        for field in (x, x.transpose(2, 3)):
            delta = field[:, :, 8:248, 8:248] - field[:, :, 8:248, 7:247]
            pooled = delta.reshape(4, 3, 30, 8, 240).mean(3)
            for signal in (delta, pooled):
                rows.append(torch.stack([signal[..., i::8].square().mean() for i in range(8)]))
        values = (torch.stack(rows) + 1e-10).sqrt()
        target = values.mean(1, keepdim=True).detach()
        reference = (torch.relu(values - target).square() / target).mean()
        torch.testing.assert_close(regular, reference, rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(
            torch.autograd.grad(regular, x)[0],
            torch.autograd.grad(reference, x)[0],
            rtol=1e-8,
            atol=1e-10,
        )

        normalized = profile(x, True)
        torch.testing.assert_close(normalized, reference, rtol=1e-9, atol=1e-10)
        gradient = torch.autograd.grad(normalized, x)[0]
        assert torch.isfinite(gradient).all()
        assert (gradient * x.detach()).sum().abs().item() < 1e-11
        if reference.item() == 0:
            assert gradient.count_nonzero() == 0
        else:
            assert gradient.norm().item() > 0


def run(name: str, smoke: bool, relative: bool) -> None:
    rng = torch.Generator().manual_seed(301)
    examples = training_images()
    model = model_for(name, "cpu").eval().to(memory_format=torch.channels_last)
    model.encoder.requires_grad_(False)
    vgg = _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    metrics = [source(tag).distance_vgg for tag in ("0113", "0115")]
    params = tuple(model.decoder.parameters())
    stats = []
    for i, (y, x) in enumerate([(384, 384), (96, 192), (704, 96), (320, 704)]):
        image = examples.roll(4 * i, 0)[:, :, y : y + 256, x : x + 256].contiguous(
            memory_format=torch.channels_last
        )
        assert image.shape == (16, 3, 256, 256)
        means, logvars = model.posterior(image)
        z = means + torch.randn(means.shape, generator=rng) * (0.5 * logvars).exp()
        sigma = SIGMA * means.std((0, 2, 3), correction=0, keepdim=True)
        noise = sigma * torch.randn(z[:4].shape, generator=rng)
        output = model.reconstruct(z)
        auxiliary = profile(model.reconstruct(z[:4] + noise) - output[:4], relative)
        gradient = torch.autograd.grad(auxiliary, params, retain_graph=True)
        entry = {}
        for multiplier, objective in zip((0.6, 2.4), metrics, strict=True):
            clean = (output - image).abs().mean() + 0.25 * objective(vgg, output, image)
            standard = torch.autograd.grad(clean, params, retain_graph=multiplier == 0.6)
            entry[str(multiplier)] = compare(gradient, standard)
        stats.append(entry)
        print(name, i, entry, flush=True)
        del z, output, auxiliary, gradient, standard, clean
        if smoke:
            break
    weights = {
        key: 0.1 / float(np.median([item[key]["relative"] for item in stats]))
        for key in ("0.6", "2.4")
    }
    print(name, weights)
    if not smoke:
        suffix = "-relative" if relative else ""
        write_json(
            FOLDER / f"calibrate-{name}{suffix}.json",
            dict(name=name, relative=relative, weights=weights, measurements=stats),
        )


def pilot_scale(seed: int, smoke: bool) -> None:
    """Compare the two penalties at fixed 0131 weights on the first sixteen batches of the 128² study."""
    trial = PhaseTrial(10, seed)
    data = torch.load(INPUTS, map_location="cpu", weights_only=True, mmap=True)
    pixels = data["images"].contiguous(memory_format=torch.channels_last)
    model = model_for(BASE, "cpu").eval().to(memory_format=torch.channels_last)
    model.encoder.requires_grad_(False)
    params = tuple(model.decoder.parameters())
    vgg = _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    objective = source(BASE).distance_vgg
    generator = torch.Generator().manual_seed(seed + 5000)
    order = np.random.default_rng(seed + 5300).permutation(STEPS)
    results = []
    for row in order[: 1 if smoke else 16]:
        image = pixels[BATCH * row : BATCH * (row + 1)]
        mean, logvar = model.posterior(image)
        z = mean + torch.randn(mean.shape, generator=generator) * (0.5 * logvar).exp()
        noise = torch.randn(z.shape, generator=trial.generator)
        output = model.reconstruct(z)
        delta = model.reconstruct(z + SIGMA * trial.data["scale"] * noise) - output
        legacy = penalty(delta, "excess")
        revised = relative_penalty(delta)
        torch.testing.assert_close(legacy, revised, rtol=0.00005, atol=1e-10)
        ordinary = (output - image).abs().mean() + 0.25 * objective(vgg, output, image)
        peak = torch.autograd.grad(legacy, params, retain_graph=True)
        ratio = torch.autograd.grad(revised, params, retain_graph=True)
        control = torch.autograd.grad(ordinary, params)
        results.append(
            dict(
                row=int(row),
                between=compare(ratio, peak),
                peaks=compare(peak, control),
                relative=compare(ratio, control),
            )
        )
    for label in ("between", "peaks", "relative"):
        values = [[r[label][k] for k in ("relative", "cosine")] for r in results]
        print(
            label,
            "norm ratio and cosine",
            np.quantile(values, [0.25, 0.5, 0.75], axis=0).round(6),
            flush=True,
        )
    if not smoke:
        write_json(
            FOLDER / f"pilot-gradient-{seed}.json", dict(coefficient=trial.scale, data=results)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--relative", action="store_true")
    parser.add_argument("--pilot-seed", type=int)
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    check()
    if args.pilot_seed is not None:
        pilot_scale(args.pilot_seed, args.smoke)
    for name in args.models:
        run(name, args.smoke, args.relative)


if __name__ == "__main__":
    main()
