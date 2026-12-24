"""Check the extracted Taiga runtime with raw and normalized image latents on CPU."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY
from stdev.vaes.taiga import EFFORTS, SOURCES, TaigaDecoder, decoder_name

PHASE = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"


@torch.inference_mode()
def check(root: Path, path: Path, raw: bool, tile: int, packing: str = "") -> None:
    """Compare a subprocess PNG to pixels produced by the installed decoder at the same precision."""
    decoder = TaigaDecoder(path, device="cpu", dtype=torch.float32)
    stride = decoder.stride
    random = torch.Generator().manual_seed(41911)
    means = torch.randn(1, decoder.channels, 160 // stride, 208 // stride, generator=random)
    name = f"{decoder.source}_{decoder.effort}" + (f"_{packing}" if packing else "")
    layout = "raw" if raw else "normalized"
    if packing:
        layout = "packed"
        file = root / (name + ".safetensors")
        grid = torch.nn.functional.pixel_unshuffle(means, 16 // stride)
        value = grid.flatten(2).transpose(1, 2).contiguous() if packing == "tokens" else grid
        save_file({"latents": value}, file)
        codes = means
    elif raw:
        file = root / (name + ".safetensors")
        save_file({"latents": means.unsqueeze(2)}, file)
        codes = decoder.normalize(means)
    else:
        file = root / (name + ".npy")
        np.save(file, means.numpy())
        codes = means
    offload = tile > 0 and decoder.metadata["architecture"] != "direct"
    state = tile > 0 and (raw or not offload)
    rgb = decoder.decode(
        codes,
        seed=917,
        core=tile,
        destination="cpu",
        offload_tokens=offload,
        offload_state=state,
        token_group=2 if state and offload else 4,
    )
    reference = rgb[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().numpy()
    if reference.shape != (160, 208, 3) or not rgb.isfinite().all():
        raise ValueError(f"Invalid render for {name}")
    del decoder
    arguments = [
        sys.executable,
        "-I",
        "decode.py",
        str(path.resolve()),
        file.name,
        "--device",
        "cpu",
        "--layout",
        layout,
        "--core",
        str(tile),
        "--name",
        name,
    ]
    if packing == "tokens":
        arguments.extend(["--image-size", "160", "208"])
    if state:
        arguments.append("--offload-state")
        if offload:
            arguments.extend(["--token-group", "2"])
    elif offload:
        arguments.append("--offload-tokens")
    subprocess.run(arguments, cwd=root, check=True)
    with Image.open(root / "outputs/analysis" / name / "0000.png") as image:
        np.testing.assert_array_equal(reference, np.asarray(image))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=int, nargs="+")
    args = parser.parse_args()
    suffix = "_preview" if args.preview else ""
    archive = EXPORTS_DIRECTORY / f"taiga_runtime{suffix}.zip"
    files = []
    if args.preview:
        for number in args.preview:
            directory = PHASE / "packages" / f"run_{number:04d}"
            (package,) = directory.glob("*.safetensors")
            files.append(package)
    else:
        files = [
            EXPORTS_DIRECTORY / decoder_name(source, effort)
            for effort in EFFORTS
            for source in SOURCES
        ]
    with tempfile.TemporaryDirectory(dir=PHASE) as scratch:
        with ZipFile(archive) as bundle:
            if bundle.testzip() is not None:
                raise ValueError(archive)
            bundle.extractall(scratch)
        root = Path(scratch) / "taiga"
        code = """import sys, pathlib
root=pathlib.Path.cwd()/'src'
sys.path.insert(0,str(root))
import stdev.vaes.taiga,stdev.vaes.flux_2_vae,stdev.vaes.minimax_h3_image_vae
from stdev.pipelines.taiga import accelerated,streamed,fused_context,preview,host
for name,module in sys.modules.items():
    if name.startswith("stdev.") and getattr(module,"__file__",None):
        assert pathlib.Path(module.__file__).resolve().is_relative_to(root),name
"""
        subprocess.run([sys.executable, "-I", "-c", code], cwd=root, check=True)
        count = 0
        for i, path in enumerate(files):
            check(root, path, i % 4 in (0, 3), 128 if i % 4 in (0, 1, 3) else 0)
            count += 1
            if "_low_" in path.name:
                check(root, path, False, 0, "grid")
                check(root, path, False, 128, "tokens")
                count += 2
    print(count, "standalone PNG comparisons passed")


if __name__ == "__main__":
    main()
