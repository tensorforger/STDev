"""Reproduce the AR11 four-call model on one example per Axis class, preserving the benchmark's noise draws."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import torch
import torch.nn.functional as functional

from stdev.benchmark.image_quality import QUALITY_BATCH_SIZE, save_image
from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from solver_probe import Trajectory

PHASE = "ar11_ayvae"
AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae"
DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "axis_examples"
RESULT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "solver_probe/0000/full/benchmark/short4"
EXAMPLES = (
    (4, "Animals", "Lion", 746, 485),
    (187, "Architecture & interiors", "Garden entrance", 520, 525),
    (287, "Cinematic", "Desert dunes", 590, 710),
    (359, "People", "Portrait", 463, 324),
    (444, "Nature & macro", "Flower", 706, 300),
    (662, "Night & neon", "City lights", 585, 570),
    (828, "Robotics", "Circuit board", 328, 648),
    (905, "Vehicles", "Sports car", 401, 599),
)


def pixels(path: Path) -> torch.Tensor:
    """Load an RGB photo as FP32 [3,H,W] in [0,1] with no change in dimensions."""
    return (
        torch.from_numpy(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        .permute(2, 0, 1)
        .float()
        .div_(255)
    )


def rgb_baseline(index: int) -> torch.Tensor:
    """The actual 512² pixel input enlarged to [3,1024,1024] RGB with bilinear interpolation."""
    original = pixels(AXIS / "low_resolution" / f"{index:04d}.png")
    assert original.shape == (3, 512, 512)
    return functional.interpolate(
        original[None], scale_factor=2, mode="bilinear", align_corners=False
    )[0]


@torch.no_grad()
def render(indices: list[int], settings: dict) -> None:
    """Recreate complete batches of eight with the frozen benchmark configuration."""
    sys.path.insert(0, str(RESEARCH_DIRECTORY / PHASE))
    from benchmark import codec, read_codes

    run = load_run(RESEARCH_DIRECTORY / PHASE / "runs/run_0000.py")
    vae = codec("ay")
    source = read_codes("low", 1000)
    engine = Trajectory(run.sampler(12, settings, False), settings["correction"])
    assert QUALITY_BATCH_SIZE == 8
    for start in sorted({i // QUALITY_BATCH_SIZE * QUALITY_BATCH_SIZE for i in indices}):
        batch = source[start : start + QUALITY_BATCH_SIZE].cuda()
        codes = engine(batch, settings["steps"])
        results = torch.cat([vae.decode(part.unsqueeze(2))[:, :3] for part in codes.split(4)])
        assert results.shape == (8, 3, 1024, 1024) and results.isfinite().all()
        for offset, prediction in enumerate(results):
            index = start + offset
            prediction = prediction.clamp(0, 1).mul(255).round().div(255)
            if start == 0:
                existing = pixels(RESULT / "images_12" / f"{index:04d}.png")
                torch.testing.assert_close(
                    (prediction.cpu() * 255).round().byte(),
                    (existing * 255).round().byte(),
                    rtol=0,
                    atol=0,
                )
            if index in indices:
                save_image(prediction, DESTINATION / "model" / f"{index:04d}.png")
        print(f"Axis batch {start:04d}–{start + 7:04d} complete", flush=True)


def gallery(examples: list[dict], models: list[dict] | None = None) -> None:
    """Write a local before-and-after viewer with relative paths and no network dependencies."""
    template = Path(__file__).with_suffix(".html").read_text()
    records = json.dumps(examples, ensure_ascii=False).replace("<", "\\u003c")
    choices = json.dumps(models, ensure_ascii=False).replace("<", "\\u003c")
    filename = "compare.html" if models else "index.html"
    html = template.replace("__EXAMPLES__", records).replace("__MODELS__", choices)
    (DESTINATION / filename).write_text(html)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare pixel references and the saved first-batch example without GPU inference.",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    dataset = json.loads((AXIS / "manifest.json").read_text())
    benchmark = json.loads((RESULT / "metrics.json").read_text())
    settings = benchmark["settings"]
    expected = dict(
        dataset=AXIS.name,
        run="run_0000",
        source="low",
        sampler="Corrected Euler",
        steps=4,
        temperature=1.0,
        seed=0,
        hff=False,
        shift=1.25,
        correction=0.55,
        weights="model",
        decoder="ay_rgb_teacher",
    )
    if any(settings[k] != v for k, v in expected.items()):
        raise ValueError(settings)
    for folder in ("bilinear", "model", "reference"):
        (DESTINATION / folder).mkdir(exist_ok=True, parents=True)
    records = []
    for index, category, title, x, y in EXAMPLES:
        name = f"{index:04d}"
        assert dataset["sample_names"][index] == name
        filename = name + ".png"
        target = AXIS / "ground_truth" / filename
        save_image(rgb_baseline(index), DESTINATION / "bilinear" / filename)
        (DESTINATION / "reference" / filename).write_bytes(target.read_bytes())
        if index < QUALITY_BATCH_SIZE:
            (DESTINATION / "model" / filename).write_bytes(
                (RESULT / "images_12" / filename).read_bytes()
            )
        records.append(
            dict(
                name=name,
                category=category,
                title=title,
                source=dataset["source_paths"][index],
                center=[x, y],
            )
        )
    assert len({r["source"].split("/")[0] for r in records}) == len(EXAMPLES) == 8
    if not args.prepare_only:
        render([row[0] for row in EXAMPLES], settings)
        gallery(records)
    weights = (
        load_run(RESEARCH_DIRECTORY / PHASE / "runs/run_0000.py").directory()
        / "checkpoints/model.safetensors"
    )
    metadata = dict(
        examples=records,
        settings=settings,
        parameters=benchmark["rows"][0]["parameters"],
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        source="Axis v1 1k by refine-axis, CC BY 4.0, https://huggingface.co/datasets/refine-axis/axis-v1_1k",
        protocol="512px benchmark RGB input enlarged 2x bilinearly or encoded with AyVAE and run through Steppe. Reference is the original benchmark target.",
    )
    (DESTINATION / "examples.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
