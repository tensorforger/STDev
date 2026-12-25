"""Exercise the exported family through the public loader on non-square RGB and RGBA inputs."""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment import (
    AXIS,
    CODEC,
    COMMIT,
    OUTPUT,
    RELEASE,
    SPACES,
    PublicPipe,
    TranslateSettings,
    UpscaleSettings,
    filename,
    public,
    sha256,
    write,
)

PRISM = BENCHMARK_DATA_DIRECTORY / "prism_recursive_256"


def sample(source: str) -> tuple[Tensor, tuple[int, int], int]:
    """Public CPU BCHW cropped codes, expected first output height and width in pixels, and row."""
    if source in ("ming", "qwen"):
        alpha = np.load(filename(PRISM, "rgba", 256), mmap_mode="r")[:, :208, :240, 3]
        index = int(np.argmax(alpha.std(axis=(1, 2))))
        if not 0 < alpha[index].mean() < 255:
            raise ValueError("No transparent reference")
        path = filename(PRISM, source + "_rgba", 256)
        height, width = 208, 240
    else:
        index = 323
        path = filename(AXIS, source, 512)
        height, width = 208, 304
    native = np.load(path, mmap_mode="r")
    stride = 8 if source in ("ay", "flux2") else 16
    if native.shape[-2:] != (int(path.stem.split("_")[-1]) // stride,) * 2:
        raise ValueError((source, native.shape))
    region = native[index : index + 1, :, : height // stride, : width // stride]
    return public(source, torch.from_numpy(region.copy())), (height, width), index


def check_codes(x: Tensor, height: int, width: int) -> None:
    """The CPU public Ay representation must be finite BCHW with 48 channels and stride eight."""
    if (
        x.shape != (1, 48, height // 8, width // 8)
        or not x.isfinite().all()
        or x.device.type != "cpu"
    ):
        raise ValueError((height, width, x.shape, x.device))


def images(
    pipe: PublicPipe, codes: Tensor, size: tuple[int, int], effort: str, tile: int | None
) -> Tensor:
    """Decode public CPU BCHW codes to finite straight CUDA RGBA [1,4,H,W] in unit range."""
    rgb, opacity = pipe.decoder.decode(
        codes, effort=effort, decode_alpha=True, tile_size=tile, output_device="cuda"
    )
    if rgb.shape != (1, 3, *size) or opacity.shape != (1, 1, *size):
        raise ValueError((rgb.shape, opacity.shape, size))
    values = torch.cat([rgb, opacity], 1).float()
    if not values.isfinite().all():
        raise FloatingPointError((size, effort, tile))
    return values.clamp(0, 1)


@torch.inference_mode()
def run(source: str, calls: int, size: int, kind: str, release: Path) -> dict:
    """Pass one non-square input through the published translator, two enlargements and all decoders."""
    pipe = PublicPipe(source, size, calls, 4, kind, release)
    raw, (h, w), index = sample(source)
    if pipe.translator is None:
        state = raw
    else:
        state = pipe.translator.translate(raw, TranslateSettings(seed=917))
        other = pipe.translator.translate(raw[:, :, None], TranslateSettings(seed=917))
        torch.testing.assert_close(state, other, atol=0, rtol=0)
    check_codes(state, h, w)
    for level in range(2):
        state = pipe.upscaler.upscale(state, UpscaleSettings(seed=index + 100000 * level))
        h, w = 2 * h, 2 * w
        check_codes(state, h, w)
    result = {}
    for effort in ("high", "medium", "low"):
        pixels = images(pipe, state, (h, w), effort, None)
        tiled = images(pipe, state, (h, w), effort, 512)
        alpha = pixels[:, 3]
        if effort == "high" and source in ("ming", "qwen") and alpha.std().item() < 0.04:
            raise ValueError(f"Lost transparency for {source}")
        if pixels[:, :3].std().item() < 0.01:
            raise ValueError(f"Degenerate output for {source}")
        change = (tiled - pixels).abs() * 255
        result[effort] = dict(
            alpha_mean=alpha.mean().item(),
            alpha_std=alpha.std().item(),
            rgb_mae=change[:, :3].mean().item(),
            rgb_max=change[:, :3].max().item(),
            alpha_mae=change[:, 3].mean().item(),
            alpha_max=change[:, 3].max().item(),
        )
    return dict(
        source=source,
        calls=calls,
        size=size,
        kind=kind,
        inputs=index,
        dimensions=[h, w],
        files=pipe.files,
        effects=result,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    parser.add_argument("--sources", nargs="+", choices=(*SPACES, "ay"), default=[*SPACES, "ay"])
    parser.add_argument(
        "--sizes", type=int, nargs="+", choices=[20, 100, 500], default=[20, 100, 500]
    )
    parser.add_argument("--calls", type=int, nargs="+", choices=[1, 4], default=[1, 4])
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--control", action="store_true")
    models.add_argument("--stock-translators", action="store_true")
    args = parser.parse_args()
    kind = "control" if args.control else "upscaler" if args.stock_translators else "candidate"
    dest = OUTPUT / "integration" / args.label
    dest.mkdir(exist_ok=True, parents=True)
    common = dict(runtime=COMMIT, ayvae=sha256(CODEC))
    for source in args.sources:
        for calls in [1] if source == "ay" else args.calls:
            for size in args.sizes:
                row = run(source, calls, size, kind, args.release)
                path = dest / f"{source}_{calls}_{size}_{kind}.json"
                record = dict(**common, **row)
                if path.exists() and json.loads(path.read_text())["files"] != row["files"]:
                    raise ValueError(f"Use a different label for {path}")
                write(path, record)
                print(
                    path.stem, [round(v["rgb_mae"], 5) for v in row["effects"].values()], flush=True
                )
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
