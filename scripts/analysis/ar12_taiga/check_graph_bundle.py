"""Compare two real generator draws in a fresh process with the gallery's CUDA graph renders."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY
from stdev.vaes.taiga import EFFORTS, SOURCES, decoder_name

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "generated"


def digest(path: Path) -> str:
    """Verify the exact consumer inputs and reference PNGs."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test(root: Path, source: str, effort: str) -> None:
    """Check two sequential graph replays with distinct seeds against independent gallery files."""
    weights = EXPORTS_DIRECTORY / decoder_name(source, effort)
    sha = digest(weights)
    baseline = []
    examples = []
    for index, name in enumerate(("portrait", "type")):
        input_file = ROOT / source / "latents" / f"{name}.safetensors"
        scene = ROOT / "selected" / source / name
        truth = scene / f"{effort}.png"
        record = json.loads((scene / "review.json").read_bytes())
        settings = record["settings"]
        if (
            record["files"][effort] != digest(truth)
            or settings["trial"]["sha256"] != digest(input_file)
            or settings["weights"][effort]["sha256"] != sha
            or settings["trial"]["source"] != source
            or settings["seed"] != 917 + index
        ):
            raise ValueError(f"Mismatched generator test at {name}")
        examples.append(load_file(input_file)["codes"])
        with Image.open(truth) as image:
            baseline.append(np.array(image))
    path = root / "examples.safetensors"
    save_file({"codes": torch.cat(examples)}, path)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "decode.py",
            str(weights),
            path.name,
            "--key",
            "codes",
            "--layout",
            "normalized",
            "--graph",
            "--name",
            effort,
        ],
        check=True,
        cwd=root,
    )
    for i, original in enumerate(baseline):
        file = root / "outputs" / "analysis" / effort / f"{i:04d}.png"
        with Image.open(file) as image:
            diff = np.asarray(image, dtype=np.int16) - original
        error = np.abs(diff)
        print(
            source,
            effort,
            i,
            "MAE",
            float(error.mean()),
            "max",
            int(error.max()),
            "changed",
            int(np.count_nonzero(diff)),
            flush=True,
        )
        np.testing.assert_array_equal(diff, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        with ZipFile(EXPORTS_DIRECTORY / "taiga_runtime.zip") as bundle:
            if bundle.testzip() is not None:
                raise ValueError("Corrupted runtime")
            bundle.extractall(temporary)
        for level in EFFORTS:
            test(Path(temporary) / "taiga", args.source, level)
    print("Six CUDA graph PNGs agree exactly", flush=True)


if __name__ == "__main__":
    main()
