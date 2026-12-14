"""Check decoder pilots on fixed generated codes and native-resolution Axis images."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from stdev.paths import BENCHMARK_CACHE_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import IMAGES, write_json
from decoder_inputs import DESTINATION, SAMPLES
from edges import line_scores
from noise import decode, encode
from noise_grid import LABELS, compose
from seams import gradient_profile, phase_profile, summarize

PHOTOS = [350, *np.linspace(0, 999, 7).round().astype(int).tolist()]
LEVELS = [0, 5, 10, 20]
MODES = {
    "clean": "Standard",
    "half": "Half penalty",
    "excess": "Peak penalty",
    "uniform": "Symmetric penalty",
}


def folder(seed: int) -> Path:
    return DESTINATION / f"transfer_{seed}"


@torch.inference_mode()
def measure_native(
    model: torch.nn.Module,
    scale: torch.Tensor,
    name: str,
    mode: str,
    seed: int,
    generated: torch.Tensor,
    smoke: bool = False,
) -> dict:
    """One draw per photo scaled by [1,32,1,1] channel deviations plus [640,128,128,3] generated RGB bytes."""
    assert not torch.cuda.is_available()
    assert len(set(PHOTOS)) == len(PHOTOS) == 8
    destination = folder(seed)
    destination.mkdir(exist_ok=True, parents=True)
    tag = f"{name}-{mode}"
    photos = PHOTOS[:1] if smoke else PHOTOS
    cache = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")
    rng = torch.Generator().manual_seed(9)
    changes = {key: [] for key in LEVELS}
    scores = {}
    for index in photos:
        original = torch.from_numpy(cache[index].copy()).permute(2, 0, 1)[None].float() / 255
        codes = encode(model, original)
        assert tuple(codes.shape) == (1, 32, 128, 128)
        noise = torch.randn(codes.shape, generator=rng) * scale
        clean = decode(model, codes)
        for level in LEVELS:
            rgb = decode(model, codes + noise * (level / 100)) if level else clean
            error = rgb - (clean if level else original)
            changes[level].append(error)
            if index == 350 and not smoke:
                key = f"{tag}_{'channel' if level else 'mean'}_{level}"
                scores[key] = float(-10 * error.square().mean().log10())
                pixels = rgb[0].permute(1, 2, 0).mul(255).round().byte().numpy()
                Image.fromarray(pixels).save(destination / f"{key}.png", compress_level=2)
    if not smoke:
        assert generated.dtype == torch.uint8 and generated.shape == (SAMPLES, 128, 128, 3)
        np.save(destination / f"{tag}.npy", generated.numpy(), allow_pickle=False)
        write_json(destination / f"{tag}.json", scores)
    results = dict(photos=photos, scale=scale.flatten().tolist())
    for level, parts in changes.items():
        delta = torch.cat(parts)
        psnr = -10 * delta.square().mean((1, 2, 3)).log10()
        stats = summarize(gradient_profile(delta, 8), phase_profile(delta, 8))
        stats.update(psnr=psnr.mean().item(), per_image=psnr.tolist())
        results[str(level)] = stats
    return results


def fixed_counts(reference: torch.Tensor, candidate: torch.Tensor, phase: int) -> torch.Tensor:
    """Evaluate [N,128,128,3] byte RGB steps at the reference's smooth sites, return [N,4] counts."""
    rows = []
    for axis in (1, 2):
        rgb = reference.transpose(2, axis)
        changed = candidate.transpose(2, axis)
        edges = torch.arange(8 + phase, 121 + phase, 8)
        central = changed[:, :, edges] - changed[:, :, edges - 1]
        before = rgb[:, :, edges - 1] - rgb[:, :, edges - 2]
        after = rgb[:, :, edges + 1] - rgb[:, :, edges]
        shape = (len(rgb), 16, 8, len(edges), 3)
        smooth = ((before.square() + after.square()).reshape(shape).mean((2, 4)) * 0.5).sqrt() < 4
        jump = central.reshape(shape).mean(2).square().mean(-1).sqrt()
        values = torch.stack(
            [smooth, smooth & (jump >= 4), smooth & (jump >= 8), jump.square() * smooth], dim=-1
        )
        rows.append(values.double().sum((1, 2)))
    return rows[0] + rows[1]


def paired(reference: np.ndarray, candidate: np.ndarray, freeze: bool) -> np.ndarray:
    """Summarize [N,128,128,3] uint8 pixels as counts per [image, phase group, count type]."""
    assert reference.shape == candidate.shape == (SAMPLES, 128, 128, 3)
    records = []
    for start in range(0, SAMPLES, 64):
        base = torch.from_numpy(reference[start : start + 64]).float()
        prediction = torch.from_numpy(candidate[start : start + 64]).float()
        values = [
            fixed_counts(base, prediction, p) if freeze else line_scores(prediction, p)
            for p in (0, -4, 4)
        ]
        records.append(torch.stack([values[0], (values[1] + values[2]) / 2], dim=1))
    return torch.cat(records).numpy()


def rates(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-image counts [N,2,4] to rates and centered influences for paired comparisons."""
    totals = counts.sum(0)
    estimates = totals[:, 1:3] / totals[:, :1]
    influence = (counts[:, :, 1:3] - counts[:, :, :1] * estimates) / counts[:, :, :1].mean(0)
    return 100 * estimates, 100 * influence


def compare(name: str, modes: list[str], seed: int) -> dict:
    from decoder_pilot import OUTPUT

    base = np.load(folder(seed) / f"{name}-clean.npy")
    clean = paired(base, base, False)
    assert np.array_equal(clean, paired(base, base, True))
    clean_rates, clean_influence = rates(clean)
    out = {}
    draws = None
    scale = None
    for mode in modes:
        result = json.loads((OUTPUT / name / f"{mode}_{seed}.json").read_text())
        stats = result["stats"]
        native = stats["native"]
        assert native["photos"] == PHOTOS
        if draws is None:
            draws = result["draws"]
            scale = native["scale"]
        assert result["draws"] == draws and scale == native["scale"]
        print(
            name,
            mode,
            "PSNR, G, spread by level",
            *[
                tuple(round(native[str(n)][key], 4) for key in ("psnr", "ratio", "max_min"))
                for n in LEVELS
            ],
        )
        candidate = np.load(folder(seed) / f"{name}-{mode}.npy")
        outcome = {}
        for fixed in (False, True):
            counts = paired(base, candidate, fixed)
            estimates, scores = rates(counts)
            diff = estimates - clean_rates
            changes = scores - clean_influence
            errors = changes.std(0, ddof=1) / SAMPLES**0.5
            contrast = (changes[:, 0] - changes[:, 1]).std(0, ddof=1) / SAMPLES**0.5
            kind = "fixed" if fixed else "own"
            if not fixed:
                expected = [
                    stats["jumps"][k] for k in ("boundary", "boundary_8", "control", "control_8")
                ]
                np.testing.assert_allclose(estimates.flatten(), 100 * np.array(expected))
            outcome[kind] = dict(
                counts=counts.sum(0).tolist(),
                rates=estimates.tolist(),
                effect=diff.tolist(),
                se=errors.tolist(),
                excess_se=contrast.tolist(),
            )
            print(
                kind,
                "percent",
                estimates.round(3).tolist(),
                "paired SE",
                errors.round(3).tolist(),
                "excess SE",
                contrast.round(3).tolist(),
            )
        out[mode] = outcome
    write_json(OUTPUT / name / f"paired_{seed}.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--modes", nargs="+", default=["clean", "half", "excess"], choices=MODES)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    assert "clean" in args.modes
    rows = []
    for name in args.models:
        compare(name, args.modes, args.seed)
        for mode in args.modes:
            tag = f"{name}-{mode}"
            rows.append(tag)
            LABELS[tag] = f"{name} · {MODES[mode]}"
    directory = folder(args.seed)
    source = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_flux2_2x" / "ground_truth" / "0350.png"
    compose(source, directory, "channel", True, rows, LEVELS, errors=True)
    file = directory / "axis-0350-errors-8x.png"
    with Image.open(file) as image:
        for i, tag in enumerate(rows):
            y = 105 + i * 353 + 33
            for j, level in enumerate(LEVELS):
                x = 13 + j * 324
                with Image.open(
                    directory / f"{tag}_{'channel' if level else 'mean'}_{level}.png"
                ) as crop:
                    original = np.asarray(crop.crop((222, 65, 542, 385)), dtype=np.int16)
                if level == 0:
                    base = original
                expected = np.clip(128 + 8 * (original - base), 0, 255) if level else original
                np.testing.assert_array_equal(
                    np.asarray(image.crop((x, y, x + 320, y + 320))), expected
                )
    target = IMAGES / ("decoder-" + "-".join(args.models) + f"-seed{args.seed}.png")
    shutil.copyfile(file, target)
    print(target)


if __name__ == "__main__":
    main()
