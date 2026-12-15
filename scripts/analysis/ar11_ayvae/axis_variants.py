"""Build the offline AR11 effort comparison from verified Axis examples and measured sampler settings."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import cv2

from stdev.paths import RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from axis_examples import DESTINATION, RESULT, gallery
from paired_fid import FEATURES

PHASE = "ar11_ayvae"


def model(folder: str, name: str, settings: dict, row: dict) -> dict:
    """Summarize measured single-image performance for the two model selectors."""
    run = settings["run"].removeprefix("run_")
    parameters = row["parameters"] / 1e6
    size = f"{parameters:.1f}M" if parameters >= 10 else f"{parameters:.2f}M"
    steps = settings["steps"]
    calls = f"{steps} call" + ("s" if steps > 1 else "")
    if not name:
        name = f"{size} · {calls}"
    weight = (
        RESEARCH_OUTPUTS_DIRECTORY / PHASE / settings["run"] / "checkpoints" / "model.safetensors"
    )
    return dict(
        folder=folder,
        name=name,
        compact=f"{size} · {calls}",
        detail=f"Run {run} · {row['sample_ms']['mean']:.2f} ms",
        metrics=f"Patch FID {row['patch_fid']:.2f} · {row['psnr']:.2f} dB",
        settings=settings,
        effort=row["effort"],
        parameters=row["parameters"],
        patch_fid=row["patch_fid"],
        psnr=row["psnr"],
        checkpoint_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
    )


def canonical(specification: str) -> dict:
    """Load one member of a canonical one-call family, with matching saved feature extraction."""
    run, effort = specification.split(":")
    if len(run) != 4 or not run.isdecimal() or not effort.isdecimal():
        raise ValueError(specification)
    folder = RESEARCH_OUTPUTS_DIRECTORY / PHASE / f"run_{run}" / "benchmark"
    record = json.loads((folder / "metrics.json").read_text())
    (row,) = [item for item in record["rows"] if item["effort"] == int(effort)]
    settings = record["settings"]
    expected = dict(
        dataset="axis_v1_1k_ayvae",
        images=1000,
        hff=False,
        source="low",
        weights="model",
        run=f"run_{run}",
        decoder="ay_rgb_teacher",
        steps=1,
        shift=1.0,
        seed=0,
        temperature=1.0,
    )
    if any(settings[key] != value for key, value in expected.items()):
        raise ValueError(settings)
    tag = run if len(record["rows"]) == 1 else f"{run}_e{effort}"
    data = json.loads((FEATURES / f"{tag}.json").read_text())
    if (
        data["settings"] != settings
        or data["effort"] != int(effort)
        or data["reference_patch_fid"] != row["patch_fid"]
    ):
        raise ValueError("The saved photos and selected benchmark do not match")
    return model(f"variants/{tag}", "", settings, row)


def build(specifications: list[str], archive: bool) -> None:
    original = json.loads((DESTINATION / "examples.json").read_text())
    samples = original["examples"]
    if len(samples) != 8 or len({item["category"] for item in samples}) != 8:
        raise ValueError("Choose exactly one photo in each Axis class")
    main = json.loads((RESULT / "metrics.json").read_text())
    full = model("model", "47.6M · 4 calls", main["settings"], main["rows"][0])
    if original["settings"] != full["settings"] or full["checkpoint_sha256"] != original["sha256"]:
        raise ValueError("The gallery and four-call teacher differ")
    baseline = json.loads((DESTINATION / "bilinear_1k.json").read_text())
    entries = [
        dict(
            folder="bilinear",
            name="Bilinear 2×",
            compact="Bilinear 2×",
            detail="512 → 1024 px",
            metrics=f"Patch FID {baseline['patch_fid']:.2f} · {baseline['psnr']:.2f} dB",
            settings=baseline,
        ),
        full,
        *(canonical(value) for value in specifications),
        dict(
            folder="reference",
            name="Original",
            compact="Original",
            detail="1024 × 1024 px",
            metrics="Axis reference",
        ),
    ]
    if len({item["name"] for item in entries}) != len(entries):
        raise ValueError("Label each active model size only once")
    files = {}
    for entry in entries:
        for sample in samples:
            path = DESTINATION / entry["folder"] / (sample["name"] + ".png")
            pixels = cv2.imread(str(path))
            if pixels is None or pixels.shape != (1024, 1024, 3):
                raise ValueError(path)
            files[path.relative_to(DESTINATION).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    gallery(samples, entries)
    output = DESTINATION / "compare.json"
    output.write_text(
        json.dumps(
            dict(**original, models=entries, files=files),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    if not archive:
        return
    path = DESTINATION / "ar11_effort_gallery.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as bundle:
        bundle.write(DESTINATION / "compare.html", "index.html")
        bundle.write(output, "compare.json")
        bundle.writestr(
            "README.txt",
            """Extract the folder, then open index.html in your browser. The gallery runs offline.
Select a model for each side, drag the divider and use 1:1 pixels to check the original scale.

The model and bilinear paths start from the same 512 × 512 RGB image. Steppe consumes its AyVAE latents. Original shows the 1024 × 1024 Axis target.
Model sizes refer to active training parameters. Times include the Steppe source encoder and sampler on one RTX 5090 and exclude VAE processing. Each measurement uses the card assigned to that run.
The scores cover all 1,000 photos. The eight lossless examples come from the same benchmark batches and noise draws.
See compare.json for the settings, source filenames and checksums. These are small clean-input research models with no HFF.

Axis v1 1k by refine-axis, licensed under CC BY 4.0.
https://huggingface.co/datasets/refine-axis/axis-v1_1k
https://creativecommons.org/licenses/by/4.0/
The images have been cropped and resized by the benchmark and enlarged or reconstructed as shown in the gallery.
""",
        )
        for filename in files:
            bundle.write(DESTINATION / filename, filename)
    with zipfile.ZipFile(path) as bundle:
        if bundle.testzip() is not None or len(bundle.namelist()) != len(files) + 3:
            raise OSError("Archive verification failed")
        for file, digest in files.items():
            if hashlib.sha256(bundle.read(file)).hexdigest() != digest:
                raise ValueError(file)
    print(path.name, len(files), "photos", path.stat().st_size, "bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "students", nargs="*", help="One RUN:EFFORT per size, for instance 0029:100 0029:20 0029:5"
    )
    parser.add_argument("--no-archive", action="store_true")
    args = parser.parse_args()
    build(args.students, not args.no_archive)


if __name__ == "__main__":
    main()
