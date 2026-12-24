"""Exercise the documented commands on a freshly extracted single-family distribution."""

import argparse
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY
from stdev.vaes.taiga import EFFORTS, SOURCES, decoder_name


def check(directory: Path, source: str) -> None:
    """Run the six examples and compare their RGB values with the saved CUDA gallery."""
    steps = (directory / "START.md").read_text().split("```bash\n")[1].split("```")[0].splitlines()
    if len(steps) != 7 or steps[0] != "sha256sum --check SHA256SUMS":
        raise ValueError("Unexpected instructions")
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], check=True, cwd=directory)
    for index, scene in enumerate(("portrait", "type")):
        for position, effort in enumerate(reversed(EFFORTS)):
            name = f"{scene}_{effort}"
            arguments = shlex.split(steps[1 + index * len(EFFORTS) + position])
            expected = [
                "python",
                "-I",
                "decode.py",
                decoder_name(source, effort),
                f"examples/{scene}.safetensors",
                "--key",
                "codes",
                "--layout",
                "normalized",
                "--graph",
                "--seed",
                str(917 + index),
                "--name",
                name,
            ]
            if arguments != expected:
                raise ValueError(name)
            subprocess.run([sys.executable, *arguments[1:]], cwd=directory, check=True)
            reference = directory / "examples" / f"{name}.png"
            actual = directory / "outputs" / "analysis" / name / "0000.png"
            with Image.open(reference) as target, Image.open(actual) as observed:
                np.testing.assert_array_equal(np.asarray(target), np.asarray(observed))
            print(name, "matches", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    selected = parser.parse_args().source
    folder = f"taiga_{selected}_v1"
    with tempfile.TemporaryDirectory(dir=ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga") as temporary:
        with ZipFile(EXPORTS_DIRECTORY / (folder + ".zip")) as archive:
            archive.extractall(temporary)
        check(Path(temporary) / folder, selected)
