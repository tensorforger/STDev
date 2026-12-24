"""Measure whether different prompts share spatial errors when their generator seed matches."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from generated_cross import CROSS, EXTRA, PROMPTS, SEEDS, SIZES
from generated_detail import gradients, patches, smooth
from generated_inputs import ROOT, SUITE, Scene, completed, path
from paired_spots import maximum

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
EFFORTS = ("high", "medium", "low")


def affinity(first: np.ndarray, second: np.ndarray, mask: np.ndarray | None) -> float:
    """Cosine of aligned [rows,columns,channels] fields after subtracting each channel's mean."""
    if first.shape != second.shape or first.ndim != 3:
        raise ValueError((first.shape, second.shape))
    if mask is None:
        a, b = (values.reshape(-1, values.shape[-1]) for values in (first, second))
    else:
        if mask.sum() < 64:
            raise ValueError("Too few common cells for this contrast")
        a, b = first[mask], second[mask]
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    norm = np.sqrt(np.sum(a * a, dtype=np.float64) * np.sum(b * b, dtype=np.float64))
    return float(np.sum(a * b, dtype=np.float64) / max(1.0e-12, norm))


def design_contrast(values: dict[tuple[int, int, int, int], float]) -> dict:
    """Compare nine shared-seed pairs with the 18 different-seed controls over different prompts."""
    if len(values) != 27:
        raise ValueError(len(values))

    def measure(order: tuple[tuple[int, ...], ...]) -> tuple[float, float, float]:
        matched, other = [], []
        for (a, b, i, j), value in values.items():
            (matched if order[a][i] == order[b][j] else other).append(value)
        return mean(matched), mean(other), mean(matched) - mean(other)

    raw = tuple(range(3))
    same, different, delta = measure((raw, raw, raw))
    choices = tuple(itertools.permutations(raw))
    hypotheses = [measure((raw, b, c))[2] for b, c in itertools.product(choices, repeat=2)]
    return dict(
        same=same,
        different=different,
        delta=delta,
        rank=sum(x >= delta - 1.0e-10 for x in hypotheses),
        orders=len(hypotheses),
    )


def code_features(source: str, scene: Scene) -> np.ndarray:
    """High-pass native codes on a shared 16-pixel grid, axes [rows,columns,features]."""
    latent = load_file(path(source, scene))["codes"]
    hp = latent - functional.avg_pool2d(latent, 3, 1, 1, count_include_pad=False)
    if source == "flux":
        hp = functional.pixel_unshuffle(hp, 2)
    return hp[0].permute(1, 2, 0).contiguous().numpy()


def pixels(folder: Path, key: str, digest: str) -> np.ndarray:
    """Check a saved RGB frame and return float byte cells [rows,columns,16,16,3]."""
    file = folder / (key + ".png")
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(file)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return patches(image[:, :, ::-1])


def color_residual(offsets: np.ndarray) -> np.ndarray:
    """High-pass channel-mean shifts, then subtract their achromatic component."""
    field = torch.from_numpy(offsets).movedim(-1, 0)[None]
    diff = field - functional.avg_pool2d(field, 5, 1, 2, count_include_pad=False)
    return (diff - diff.mean(1, keepdim=True))[0].movedim(0, -1).numpy()


def rgb_features(folder: Path, report: dict) -> tuple[np.ndarray, dict]:
    """Measure extra texture and isolated chromatic differences against corresponding stock decodes."""

    def load(name: str) -> np.ndarray:
        return pixels(folder, name, report["files"][name])

    first, second = load("stock"), load("stock_mean")
    mask = smooth(first, second)
    maps = {}
    for suffix, reference in (("", first), ("_mean", second), ("_repeat", first)):
        stock_gradient = gradients(reference)
        stock_rgb = reference.mean((2, 3))
        for effort in EFFORTS:
            if suffix == "_repeat" and effort == "low":
                continue
            name = effort + suffix
            cells = load(name)
            maps[name + "_chroma"] = color_residual(cells.mean((2, 3)) - stock_rgb)
            maps[name + "_texture"] = (gradients(cells) - stock_gradient)[:, :, None]
    return mask, maps


def check_identity(source: str, scene: Scene, trial: dict, weights: dict) -> dict:
    """Require each draw to use its own decoder seed and the selected packages."""
    folder = ROOT / "selected" / source / scene.name
    row = json.loads((folder / "review.json").read_bytes())
    info = row["settings"]
    sequence = SUITE + EXTRA
    if (
        info["trial"] != trial
        or info["seed"] != 917 + sequence.index(scene)
        or not info["repeat"]
        or info["stage"] != "selected"
    ):
        raise ValueError(scene)
    for level in EFFORTS:
        if info["weights"][level]["sha256"] != weights[source, level]:
            raise ValueError((scene.name, level))
    return row


def compare(source: str, size: int, weights: dict) -> dict:
    """Compute the crossed prompt-by-seed table at one exact resolution."""
    lookup = {(s.prompt, s.seed): s for s in CROSS if s.width == size}
    cells = {}
    draws = []
    for i, caption in enumerate(PROMPTS):
        for j, seed in enumerate(SEEDS):
            scene = lookup[caption.prompt, seed]
            trial = completed(source, scene)
            if not trial:
                raise FileNotFoundError(scene.name)
            fields = {"latent": code_features(source, scene)}
            mask = None
            record = dict(scene=scene.name, seed=seed, caption=caption.name, sha256=trial["sha256"])
            if weights:
                report = check_identity(source, scene, trial, weights)
                mask, rgb = rgb_features(ROOT / "selected" / source / scene.name, report)
                fields.update(rgb)
                record.update(cells=int(mask.sum()), decoder_seed=report["settings"]["seed"])
                record["peak"] = {
                    level: {
                        mode: report["efforts"][level][mode]["flat"]
                        for mode in ("direct", "control")
                    }
                    for level in EFFORTS
                }
            cells[i, j] = (mask, fields)
            draws.append(record)
    measurements = {}
    shared = {}
    for a, b in itertools.combinations(range(3), 2):
        for i, j in itertools.product(range(3), repeat=2):
            mask_a, left = cells[a, i]
            mask_b, right = cells[b, j]
            common = (mask_a & mask_b) if weights else None
            pair = (a, b, i, j)
            for field in left:
                if "_repeat_" in field:
                    continue
                value = affinity(left[field], right[field], None if field == "latent" else common)
                measurements.setdefault(field, {})[pair] = value
            if common is not None:
                for level, metric in itertools.product(EFFORTS, ("chroma", "texture")):
                    found = maximum(left, right, common, level, metric)
                    found.update(
                        seed_a=SEEDS[i],
                        seed_b=SEEDS[j],
                        scene_a=lookup[PROMPTS[a].prompt, SEEDS[i]].name,
                        scene_b=lookup[PROMPTS[b].prompt, SEEDS[j]].name,
                        cells=int(common.sum()),
                    )
                    shared.setdefault(level + "_" + metric, {})[pair] = found
                measurements.setdefault("latent_smooth", {})[pair] = affinity(
                    left["latent"], right["latent"], common
                )
    stats = {key: design_contrast(vals) for key, vals in measurements.items()}
    print(source, size, "same, different, delta, rank / 36")
    for key, r in stats.items():
        print(key, *(round(r[n], 4) for n in ("same", "different", "delta")), r["rank"], flush=True)
    return dict(
        size=size,
        source=source,
        draws=draws,
        contrasts=stats,
        shared={
            key: dict(
                maxima=design_contrast({p: r["value"] for p, r in table.items()}),
                matched=max(
                    (r for r in table.values() if r["seed_a"] == r["seed_b"]),
                    key=lambda r: r["value"],
                ),
                different=max(
                    (r for r in table.values() if r["seed_a"] != r["seed_b"]),
                    key=lambda r: r["value"],
                ),
            )
            for key, table in shared.items()
        },
        pairs=[
            dict(
                prompt_a=PROMPTS[a].name,
                prompt_b=PROMPTS[b].name,
                seed_a=SEEDS[i],
                seed_b=SEEDS[j],
                **{k: v[a, b, i, j] for k, v in measurements.items()},
            )
            for a, b, i, j in measurements["latent"]
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument("--latents", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--size", type=int, choices=SIZES)
    args = parser.parse_args()
    if args.size and args.write:
        parser.error("Write both resolutions together")
    weights = (
        {}
        if args.latents
        else {
            (r["source"], r["effort"]): r["sha256"]
            for r in json.loads((PHASE / "artifacts.json").read_bytes())
            if r["kind"] == "decoder"
        }
    )
    if not args.latents and len(weights) != 6:
        raise ValueError("Incomplete selection")
    res = [compare(args.source, n, weights) for n in SIZES if not args.size or args.size == n]
    if args.write:
        suffix = "_latents" if args.latents else ""
        file = PHASE / f"imprint_{args.source}{suffix}.json"
        if not args.latents:
            previous = PHASE / f"imprint_{args.source}_latents.json"
            if previous.exists():
                for a, b in zip(json.loads(previous.read_bytes()), res, strict=True):
                    np.testing.assert_allclose(
                        [r["latent"] for r in a["pairs"]],
                        [r["latent"] for r in b["pairs"]],
                        atol=1.0e-6,
                        rtol=0,
                    )
        file.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
