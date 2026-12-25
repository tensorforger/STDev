"""Prepare a portable set of all three recursive upscalers and verify the archived bytes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from stdev.paths import EXPORTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_release import RELEASE, locate
from runtime import COMMIT


def instructions(manifest: dict) -> str:
    rows = []
    for size in (500, 100, 20):
        spec = manifest["models"][f"ay_{size}"]
        rows.append(f"| {size}M | `{spec['name']}` | {spec['run']:04d} | {spec['bytes']:,} |")
    inventory = "\n".join(rows)
    return f"""# Steppe-AyVAE-Recursive

AR13 one-step upscalers for Steppe 2.0. Choose one file. The 500M
model gives the best average patch FID, 100M is a smaller option,
and 20M has the smallest weight file.

| Size | File | EMA run | Bytes |
|---|---|---:|---:|
{inventory}

## Using the weights

Use the Steppe 2.0 single-step Ay upscaler loader and the regular
AyVAE-2D weights. These are full replacements for the upscaler.
Keep the existing translator for the input latent space. Translate
once and reuse the same upscaler for every doubling. Skip translation
if the input already uses AyVAE. One pass gives 2×, two give 4×.
Use a fresh seed per pass and decode at the end. For the evaluated
defaults select automatic detail, guidance 1 and the High decoder.

This example uses the `steppe` module from ComfyUI-Steppe 2.0.0,
revision `{manifest["runtime"]}`. It assumes the 100M file and
the separate AyVAE-2D file are in the current directory. The
input `ay_latents` is a public Steppe Ay tensor with dimensions
[batch, 48, height / 8, width / 8]. HFF −1 selects automatic detail.

```python
import torch
from steppe import UpscaleSettings, load_ayvae, load_upscaler_file

vae_file = "ayvae_2d.safetensors"
vae = load_ayvae(vae_file, device="cuda")
upscaler = load_upscaler_file(
    "{manifest["models"]["ay_100"]["name"]}", resolve_vae=lambda: vae_file
)
upscaler.model.cuda().eval().requires_grad_(False)
with torch.inference_mode():
    state = ay_latents
    for level in range(2):
        options = UpscaleSettings(seed=720 + 100000 * level, hff=-1.0, guidance=1.0)
        state = upscaler.upscale(state, options)
    rgb, alpha = vae.decode(state, effort="high", decode_alpha=True)
```

## Evaluation

Axis v1 1k, 1024², one-call released H3, FLUX.2 and Wan 2.1 translation,
same-size Steppe 2.0 comparison, frozen Ay High, automatic detail and
guidance 1. The training evaluation uses CUDA draws with translator
seed 917, the image index for the first doubling and an offset of
100,000 for each following step. The public runtime draws on CPU, so
an individual sample can differ from the training evaluation.

| Size | Stock → Recursive 2× | Stock → Recursive 4× |
|---|---:|---:|
| 500M | 3.371 → 2.436 | 13.621 → 6.968 |
| 100M | 3.349 → 2.636 | 13.102 → 7.429 |
| 20M | 4.384 → 3.127 | 17.380 → 9.168 |

The table uses geometric means of patch FID across the three sources.
Lower is better. Scores are for automatic detail. Recursive enlargement
can invent fine detail. Inspect lettering, faces, severe noise and repeated
textures closely. The 20M model has more individual fidelity regressions.
Use the per-file SHA-256 digests in `manifest.json` or run
`sha256sum --check SHA256SUMS` from this directory.
"""


def create(directory: Path, destination: Path) -> None:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    models = manifest["models"]
    if manifest["runtime"] != COMMIT or set(models) != {"ay_500", "ay_100", "ay_20"}:
        raise ValueError("Expected all three Steppe 2.0 student sizes")
    hashes = {}
    for size, number in ((500, 162), (100, 165), (20, 167)):
        spec = models[f"ay_{size}"]
        if (
            spec.get("manual_detail", {}).get("parent", spec["run"]) != number
            or spec["weights"] != "ema"
        ):
            raise ValueError((size, "Incorrect measurement provenance"))
        path = locate(directory, spec)
        hashes[path.name] = spec["sha256"]
    readme = directory / "README.md"
    readme.write_text(instructions(manifest))
    for path in (manifest_path, readme):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    sums = directory / "SHA256SUMS"
    sums.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())))
    pending = destination.with_suffix(".pending")
    with ZipFile(pending, "w", compression=ZIP_STORED) as archive:
        for name in sorted(hashes):
            archive.write(directory / name, name)
        archive.write(sums, sums.name)
    with ZipFile(pending) as archive:
        if (
            set(archive.namelist()) != set(hashes) | {sums.name}
            or archive.read(sums.name) != sums.read_bytes()
        ):
            raise ValueError("Incorrect ZIP inventory")
        for name, expected in hashes.items():
            with archive.open(name) as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(name)
    pending.replace(destination)
    with destination.open("rb") as handle:
        print(
            destination,
            destination.stat().st_size,
            hashlib.file_digest(handle, "sha256").hexdigest(),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=RELEASE)
    args = parser.parse_args()
    create(args.release, EXPORTS_DIRECTORY / (args.release.name + ".zip"))


if __name__ == "__main__":
    main()
