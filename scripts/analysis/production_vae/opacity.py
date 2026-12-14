"""Evaluate the AR10 layer, stroke, fade and perturbation tests on a production bundle."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import REPOSITORY_ROOT, RESEARCH_DIRECTORY
from stdev.pipelines.vae.selection import write_json
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
import transparent

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "rgba"))
import cues
import endpoints
import fades
import robustness
import strokes


def stroke_metrics(root: Path) -> dict:
    """Pool thin-stroke counts across both official views using AR10 thresholds."""
    reference, rows = transparent.data()
    actual = np.load(root / "roundtrips.npy", mmap_mode="r")
    kinds = np.array([row["kind"] for row in rows])
    counts = np.zeros((len(kinds), 2, len(strokes.LEVELS), 8), dtype=np.int64)
    for index in range(len(actual)):
        target = np.ascontiguousarray(reference[index, :, :, 3])
        guess = np.ascontiguousarray(actual[index, :, :, 3])
        for column, level in enumerate(strokes.LEVELS):
            counts[index // 2, index % 2, column] = strokes.counts(target, guess, level)
    groups = {
        "native": np.arange(len(rows)) < 1024,
        **{kind: kinds == kind for kind in sorted(set(kinds))},
    }
    np.save(root / "strokes.npy", counts)
    return {
        name: {
            str(level): strokes.ratios(counts[mask, :, column].sum((0, 1)))
            for column, level in enumerate(strokes.LEVELS)
        }
        for name, mask in groups.items()
    }


@torch.no_grad()
def full(codec: SteppeRGBAVAE, root: Path) -> None:
    cv2.setNumThreads(1)
    result = transparent.evaluate(codec.model, root)
    write_json(root / "full.json", result)
    strokes_result = stroke_metrics(root)
    write_json(root / "strokes.json", strokes_result)
    settings = json.loads((root / "settings.json").read_text())
    pixels, rows = transparent.data()
    truth = pixels[..., 3].reshape(len(rows), 2, 256, 256)
    diagnostic = endpoints.evaluate(root, truth, [row["kind"] for row in rows], settings)
    write_json(root / "endpoints.json", diagnostic)
    if diagnostic["groups"]["faint_interiors"]["recorded"]["faint"]["pixels"] != 21348:
        raise ValueError("Unexpected count of faint interior pixels")
    lettering = cues.evaluate(codec.model, root, settings, settings["sha256"])
    write_json(root / "cues.json", lettering)
    if codec.preset == "teacher" and any(
        lettering["results"][case]["change"] for case in ("extend", "constant", "photo")
    ):
        raise ValueError("Opacity teacher changed in response to unrelated RGB")
    print(
        "Native complete",
        result["metrics"]["native"]["composite_patch_fid"],
        "thin text",
        strokes_result["text"]["128"]["thin_dice"],
        "thin text on extended color",
        lettering["results"]["extend"]["thin_dice"],
        "faint erased",
        diagnostic["groups"]["faint_interiors"]["recorded"]["faint"]["at_zero"],
        flush=True,
    )


def raw_means(codec: SteppeRGBAVAE, pixels: torch.Tensor) -> torch.Tensor:
    """[B,4,256,256] straight RGBA in [0,1] to raw FP32 [B,48,32,32] codes."""
    return torch.cat([codec.encode_raw(batch)[:, :, 0] for batch in pixels.split(8)])


@torch.no_grad()
def fade_test(codec: SteppeRGBAVAE, root: Path) -> None:
    _, held, groups = robustness.corpus(False)
    ids = np.flatnonzero(groups != "photo")
    labels = groups[ids]
    source = robustness.pixels(held[ids], "cuda")
    original = fades.planes(source, 255)
    results = {}
    selections = dict(
        native=np.isin(labels, robustness.CATEGORIES[:4]),
        external=np.isin(labels, robustness.CATEGORIES[4:6]),
    )
    previous = None
    for level in fades.LEVELS:
        target = fades.planes(source, level)
        faded = source.clone()
        faded[:, 3] = target / 255
        actual = robustness.render(codec.model, raw_means(codec, faded), 8)[:, 3].mul(255).round()
        entry = {}
        for group, mask in selections.items():
            entry[group] = fades.metrics(actual[mask], target[mask], original[mask])
            if previous is not None:
                entry[group]["decreased"] = float((actual[mask] < previous[mask]).float().mean())
        results[str(level)] = entry
        previous = actual
    write_json(root / "fades.json", dict(subjects=len(ids), levels=results))
    print(
        "Native fades", {level: row["native"]["dice"] for level, row in results.items()}, flush=True
    )


@torch.no_grad()
def responses(codec: SteppeRGBAVAE, root: Path) -> None:
    training, held, labels = robustness.corpus(False)
    train = raw_means(codec, robustness.pixels(training, "cuda"))
    scale = train.std((0, 2, 3), keepdim=True)
    source = robustness.pixels(held, "cuda")
    mean = raw_means(codec, source)
    clean = robustness.render(codec.model, mean, 8)
    results = dict(clean=robustness.change(source, source, clean, labels))
    generator = torch.Generator().manual_seed(765)
    perturbation = torch.randn(mean.shape, generator=generator).cuda() * scale * 0.1
    for name, region in (
        ("noise", slice(None)),
        ("rgb", slice(0, 32)),
        ("opacity", slice(32, None)),
    ):
        changed = mean.clone()
        changed[:, region] += perturbation[:, region]
        prediction = robustness.render(codec.model, changed, 8)
        results[name + "_10"] = robustness.change(source, clean, prediction, labels)
    modified = source.clone()
    noise = torch.rand(source[:, :3].shape, generator=generator).cuda()
    modified[:, :3] = torch.where(source[:, 3:] == 0, noise, source[:, :3])
    changed = raw_means(codec, modified)
    torch.testing.assert_close(changed[:, 32:], mean[:, 32:], atol=0, rtol=0)
    prediction = robustness.render(codec.model, changed, 8)
    results["hidden_random"] = robustness.change(source, clean, prediction, labels)
    modified = source.clone()
    modified[:, 3:] = 1
    changed = raw_means(codec, modified)
    torch.testing.assert_close(changed[:, :32], mean[:, :32], atol=0, rtol=0)
    results["opaque"] = robustness.change(
        source, clean, robustness.render(codec.model, changed, 8), labels
    )
    write_json(
        root / "responses.json",
        dict(
            subjects=len(held),
            calibration=len(training),
            seed=765,
            scale=scale.flatten().tolist(),
            results=results,
        ),
    )
    print(
        "Response",
        results["noise_10"]["grid"]["photo_rgb"]["boundary"],
        "hidden alpha change",
        results["hidden_random"]["native"]["alpha_change"],
        flush=True,
    )
