"""Package the inference modules and optional decoder digests for use outside a checkout."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from stdev.paths import EXPORTS_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY

MODULES = {
    "": "paths weights",
    "training": "run_paths",
    "vaes": "vae taiga minimax_h3_image_vae flux_2_vae",
    "pipelines/ayvae": "translator rgb_source",
    "pipelines/flux2": "model distill/student",
    "pipelines/vae": "model selection alpha decoder",
    "pipelines/taiga": (
        "__init__ direct bridge transport tiles readout streamed host replay preview "
        "accelerated fused_preview fused_context fused_flow fused_rgb float8 partial"
    ),
}
INSTRUCTIONS = """# Taiga image decoder runtime

This folder contains inference code. Supply one matching decoder
safetensors file and spatial latent means. Model weights and native
encoders are separate. The included license applies to the source code.

Use Python 3.12 and install PyTorch for your hardware, safetensors,
NumPy and Pillow. The optional CUDA acceleration path also uses Triton.
A CPU run uses FP32 and is suitable for a small integration check.
On CUDA, the model uses BF16.

## Decode a batch

From this extracted folder run

```bash
python -I decode.py taiga_flux_v1_medium_bf16.safetensors codes.npy --layout normalized
python -I decode.py taiga_h3_v1_high_bf16.safetensors raw.safetensors --key latents --layout raw --core 512 --offload-tokens --optimized --name tiled
```

The first example expects normalized FLUX.2 spatial means. The second
accepts an H3 raw posterior mode from a native encoder. Each image is
decoded independently. Output is saved in outputs/analysis under the
chosen name, by default taiga_decode. The first image uses seed 917.
Use --seed to change it. Each following image increments the seed.
Deterministic models ignore this setting. Use a different --name
for a second run.

| Model | Input shape for H by W RGB | Normalized convention |
|---|---|---|
| H3 Image | B × 24 × H/16 × W/16 | H3 per-channel mean and standard deviation |
| FLUX.2 | B × 32 × H/8 × W/8 | Normalize in packed 2×2 groups and unpack to 32 channels |

H and W must be divisible by 16. In the 24 December revision the
runtime masks partial predictor windows and stops the spatial MLP at
the image boundary. This removes a bottom or right border error when
an output side is divisible by 16 but not 64. The same weights work
in full-frame, tiled, host-state and CUDA graph paths. Both axes
divisible by 64 use the original path. Low has no predictor windows.

A singleton time dimension after
the channels is also accepted. Use a floating tensor in .npy or
.safetensors. Use --layout raw once on a native
posterior mode, before any normalization. Use --layout normalized
for a model trained with these normalized conventions. Use the
same encoder variant as in training.

Use --layout packed for normalized stride-16 image tokens in a
B × D × H/16 × W/16 grid. D is 24 on H3. On FLUX.2, D is 128
in channel, row offset, column offset order for each 2×2 cell.
For a B × N × D raster sequence, also pass --image-size HEIGHT WIDTH
in RGB pixels. N must equal (H/16) × (W/16). Remove all non-image
tokens and restore row-major spatial order first. These inputs have
already been normalized. Use decoder.unpack(tokens, (height, width))
to get spatial means in Python.

```bash
python -I decode.py taiga_flux_v1_low_bf16.safetensors image_tokens.npy --layout packed --image-size 1024 1536 --name packed
```

## Python API

Add this folder's src directory to your Python import path, as done
in decode.py. Import the decoder in an environment where another
version of stdev has not been imported.

```python
from stdev.vaes.taiga import TaigaDecoder

decoder = TaigaDecoder("taiga_h3_v1_high_bf16.safetensors", device="cuda")
codes = decoder.normalize(raw_means)
pixels = decoder.decode(codes, seed=917).clamp(0, 1)
```

The API returns unclipped float32 RGB in B × 3 × H × W on the unit
scale. Feed the whole code tensor to the tiled renderer so it can share
the global statistics, spatial map and texture noise. Use
`decoder.decode(codes, core=512, destination="cpu", seed=917)` for
CPU assembly. Cores count output pixels in multiples of 64. On a
bridge or transport model, add `offload_tokens=True` to move the wide
intermediate maps to host memory. Some coarse maps still scale with
image area. A direct model requires no token offload.

On a direct decoder, `offload_state=True` pools one global
descriptor across all input tiles and keeps full-frame data on
the host. Use this without token transfer options.
On a bridge or transport decoder, `offload_state=True` also
keeps the solver and the global spatial conditioning maps in
CPU RAM. Use CPU input, `decoder.normalize(raw_means, on_cpu=True)`
when normalization is needed, and a CPU destination. Seeded noise
then comes from the CPU generator, which differs from a CUDA draw
at the same seed. The CLI option is --offload-state. Optional
--pin-tokens uses CUDA with cuda-bindings and page-locked host
buffers. Both offload modes require a positive --core.

For variable shapes on CUDA, use `fast = decoder.accelerated()`
once, then call fast.decode as above. For many calls at one shape
use `graph = decoder.capture(codes, optimized=True)` once and
`graph(codes, seed=917)` repeatedly with FP32 on the same device.
For Low include `fused_context=True, fused_rgb=True` in the
capture call. These switches support up to 65,536 stride-16 sites.
The CLI option --graph enables the measured CUDA graph path for
an entire batch, including these Low options. It requires a fixed
image size and full-frame inference. Timing begins after capture
in the benchmark. Loading and PNG output are separate costs.
The specialized kernels can change numerical rounding. Keep model
weights and input shape fixed during replay.

To reproduce the generated portrait from the test vectors, place
the matching safetensors decoder beside decode.py and extract
taiga_generated_latents.zip here. Run

```bash
python -I decode.py taiga_flux_v1_high_bf16.safetensors flux/latents/portrait.safetensors --key codes --layout normalized --graph --seed 917 --name klein
```

On CUDA devices supporting E4M3 matrix multiplication, a flow
decoder can also use `fast = decoder.float8(calibration)`.
Supply a small batch of normalized training means, for example
eight 1024² training images. Keep validation images separate.
This fits fixed scales on the selected weights and replaces four
dense projections in each predictor block. Call fast.decode as
above or use `graph = fast.capture(codes)`. Quality and timing
can change. The original object keeps its BF16 weights.

The optional TaigaVAE wrapper also needs a compatible Diffusers
installation and a local directory containing the original encoder.
"""


def put(archive: ZipFile, name: str, content: bytes) -> None:
    info = ZipInfo("taiga/" + name)
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, content)


def write(include_manifest: bool) -> Path:
    """Copy a fixed list of source modules without training data, access keys or weights."""
    filename = "taiga_runtime.zip" if include_manifest else "taiga_runtime_preview.zip"
    destination = EXPORTS_DIRECTORY / filename
    destination.parent.mkdir(exist_ok=True, parents=True)
    pending = destination.with_suffix(".tmp")
    with ZipFile(pending, mode="w") as archive:
        put(archive, "LICENSE", (REPOSITORY_ROOT / "LICENSE").read_bytes())
        put(archive, "decode.py", Path(__file__).with_name("decode.py").read_bytes())
        modules = Path("src/stdev")
        put(archive, (modules / "__init__.py").as_posix(), b"")
        for folder, names in MODULES.items():
            for name in names.split():
                relative = modules / folder / f"{name}.py"
                put(archive, relative.as_posix(), (REPOSITORY_ROOT / relative).read_bytes())
        packages = ("torch", "numpy", "pillow", "safetensors", "triton", "diffusers")
        readme = INSTRUCTIONS + "\n## Versions on the research machine\n\n"
        for package in packages:
            readme += f"* {package} {version(package)}\n"
        if include_manifest:
            rows = json.loads((RESEARCH_DIRECTORY / "ar12_taiga/artifacts.json").read_text())
            metadata = {
                row["filename"]: {
                    key: row[key] for key in ("sha256", "bytes", "source", "effort", "run")
                }
                for row in rows
                if row["kind"] == "decoder"
            }
            if len(metadata) != 6:
                raise ValueError("Expected six decoder digests")
            put(
                archive,
                "decoders.json",
                (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode(),
            )
            readme += (
                "\nThe file decoders.json records the six selected weights and SHA-256 digests.\n"
            )
        put(archive, "README.md", readme.encode())
    os.replace(pending, destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview", action="store_true", help="Build without the final weight manifest"
    )
    print(write(not parser.parse_args().preview))
