"""Measure how much of the output texture agrees with the actual Axis photo."""

import argparse
import csv
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fidelity import SIZE, SOURCE, analyze, image_folder, spectrum
from harmonics import bands, summarize

FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "frequency"
RINGS = ("1/64–1/8", "1/8–1/4", "1/4–3/8", "3/8–1/2")
NAMES = (*RINGS, *(f"{i}/8 r{r}" for i in [1, 2, 3] for r in [0, 3, 8, 16]))


@lru_cache(maxsize=1)
def masks() -> tuple[torch.Tensor, torch.Tensor]:
    """CPU separable Hann [1024,1024] and [1024×513,16] radial and harmonic weights for a real FFT."""
    row = torch.hann_window(SIZE, periodic=False)
    frequency = torch.fft.fftfreq(SIZE)
    radius = (frequency[:, None] ** 2 + frequency[None, :] ** 2).sqrt()
    rings = [(radius >= max(1 / 64, i / 8)) & (radius < (i + 1) / 8) for i in range(4)]
    whole = torch.stack(rings + [mask for _, _, mask in bands()])
    weights = whole[:, :, : SIZE // 2 + 1].double()
    weights[:, :, 1:-1] *= 2
    torch.testing.assert_close(weights.sum((1, 2)), whole.sum((1, 2)).double())
    return row[:, None] * row[None, :], weights.flatten(1).T.contiguous()


@torch.no_grad()
def statistics(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """From two equally shaped [B,3,1024,1024] RGB images in [0,1] get CPU [B,16,3] luma moments."""
    assert output.shape == target.shape and tuple(output.shape[1:]) == (3, SIZE, SIZE)
    window, weights = masks()

    def transform(images: torch.Tensor) -> torch.Tensor:
        """Rounded [B,3,1024,1024] floats to complex64 CPU spectra [B,1024,513]."""
        rgb = images.detach().cpu().movedim(1, -1).mul(255).round()
        luma = rgb @ rgb.new_tensor([0.2126, 0.7152, 0.0722])
        return torch.fft.rfft2(luma * window)

    x, y = transform(target), transform(output)
    terms = torch.stack(
        (
            x.real.square() + x.imag.square(),
            y.real.square() + y.imag.square(),
            x.real * y.real + x.imag * y.imag,
        ),
        dim=1,
    )
    return (terms.flatten(2).double() @ weights).transpose(1, 2).contiguous()


def save(path: Path, records: list[torch.Tensor]) -> None:
    """Save CPU moments in [N,16,3] order, one row per photo."""
    values = torch.cat(records)
    assert values.isfinite().all() and values.shape[1:] == (len(NAMES), 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values.numpy())
    temporary.replace(path)


def ratios(values: np.ndarray) -> np.ndarray:
    """Return power, transfer, projected power, remaining power, correlation and relative error."""
    ground, estimate, cross = np.moveaxis(values, -1, 0)
    power = estimate / ground
    gain = cross / ground
    linked = gain**2
    rest = power - linked
    assert rest.min() > -1e-5
    return np.stack(
        (power, gain, linked, rest, gain / np.sqrt(power), power + 1 - 2 * gain), axis=-1
    )


def png_moments(predictions: Path, count: int) -> torch.Tensor:
    """Measure 16 or 32 saved [3,1024,1024] PNG pairs using the same code as the full benchmark."""
    from steppe_steps import pixels

    rows = []
    for start in range(0, count, 4):
        x, y = [
            torch.cat([pixels(folder, i) for i in range(start, min(start + 4, count))])
            for folder in (SOURCE, predictions)
        ]
        rows.append(statistics(y, x))
    return torch.cat(rows)


def check(name: str) -> None:
    """Test the real-FFT weights against two independent full-spectrum measurements."""
    from steppe_steps import pixels

    start = time.monotonic()
    path = image_folder(name)
    measured = png_moments(path, 32)
    rows = ratios(measured.sum(0).numpy())
    original = spectrum(SOURCE)
    output = spectrum(path)
    radial = analyze(original, output)
    harmonic = summarize(original, output)
    expected = np.array(
        [[a["power"], a["transfer"], a["correlation"], a["relative_error"]] for a in radial]
        + [[a["power"], a["gain"], a["correlation"], a["error"]] for a in harmonic]
    )
    actual = rows[:, [0, 1, 4, 5]]
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-6)
    controls = pixels(SOURCE, 0)
    before = controls.clone()
    pseudo = (controls * 0.5).clamp(0, 1)
    normal = statistics(controls, controls)
    np.testing.assert_allclose(
        ratios(normal[0].numpy()), np.tile([1, 1, 1, 0, 1, 0], (16, 1)), atol=1e-6
    )
    mirrored = statistics(pseudo.transpose(2, 3), controls.transpose(2, 3))
    torch.testing.assert_close(statistics(pseudo, controls), mirrored, rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(before, controls, rtol=0, atol=0)
    print(
        "Verified",
        name,
        "32 PNGs, 16 regions, max difference",
        np.abs(expected - actual).max(),
        "seconds",
        round(time.monotonic() - start, 1),
        flush=True,
    )


def estimates(values: np.ndarray) -> np.ndarray:
    """Point estimates and 10,000 bootstrap replications of a ratio of pooled spectral energies."""
    samples = len(values)
    rng = np.random.default_rng(20261212)
    draws = [values.sum(0, keepdims=True)]
    for _ in range(40):
        ids = rng.integers(0, samples, (250, samples))
        counts = np.bincount(
            (ids + samples * np.arange(len(ids))[:, None]).ravel(), minlength=len(ids) * samples
        ).reshape(-1, samples)
        draws.append((counts @ values.reshape(samples, -1)).reshape(-1, *values.shape[1:]))
    return ratios(np.concatenate(draws))


def report(names: list[str], minute: int, verify: bool) -> None:
    from patch_effect import DESTINATION, steps_root

    records = []
    print("region model power transfer projected residual correlation relative_error")
    for name in names:
        if minute:
            path = steps_root(name, minute)
            file = path / "frequency.npy"
            predictions = path / "images"
        else:
            file = DESTINATION / f"{name}_frequency.npy"
            predictions = image_folder(name)
        values = np.load(file)
        assert values.shape == (1000, len(NAMES), 3)
        if verify:
            np.testing.assert_allclose(
                values[:32], png_moments(predictions, 32).numpy(), rtol=2e-5, atol=2e-7
            )
        stats = estimates(values)
        if not records:
            base = stats
            sources = values[:, :, 0]
        np.testing.assert_allclose(sources, values[:, :, 0], rtol=2e-6)
        delta = stats - base
        intervals = np.quantile(delta[1:], [0.025, 0.975], axis=0)
        for i, region in enumerate(NAMES):
            if i in (0, 1, 2, 3, 4):
                print(region, name, *np.round(stats[0, i], 5).tolist())
            for j, metric in enumerate(
                ["power", "transfer", "projected", "remaining", "correlation", "relative_error"]
            ):
                records.append(
                    dict(
                        name=name,
                        reference=names[0],
                        minute=minute,
                        region=region,
                        metric=metric,
                        value=stats[0, i, j],
                        delta=delta[0, i, j],
                        low=intervals[0, i, j],
                        high=intervals[1, i, j],
                    )
                )
    FOLDER.mkdir(parents=True, exist_ok=True)
    target = FOLDER / f"axis-{minute}-{'-'.join(names)}.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--minute", type=int, default=0)
    args = parser.parse_args()
    if args.check:
        for model in args.names:
            check(model)
    else:
        report(args.names, args.minute, args.verify)
