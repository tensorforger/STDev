"""Isolate the errors of fitted paths before the first RGB update on a new latent space."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.transport import Transport
from stdev.vaes.taiga import TaigaDecoder

sys.path[:0] = [str(Path(__file__).parent), str(REPOSITORY_ROOT / "scripts/pipelines/taiga")]
from adapt import description, restore
from preview_start import scores
from transfer import finer

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"


def center(values: Tensor, stride: int) -> Tensor:
    """Full 1024² image features [B,D,1024/s,1024/s] to the center 512² at the same stride s."""
    if values.shape[2:] != (1024 // stride, 1024 // stride):
        raise ValueError(values.shape)
    area = slice(256 // stride, 768 // stride)
    return values[:, :, area, area].contiguous(memory_format=torch.channels_last)


def swaps(
    models: list[Bridge | Transport], frames: list[Tensor], noise: Tensor
) -> dict[str, Tensor]:
    """Combine fitted and original paths of a decoder and its frozen donor before RGB training.

    args:
        models: newly calibrated decoder followed by the original donor
        frames: normalized [B,C,1024/s,1024/s] new and donor training means
        noise: FP32 unit noise [B,32,64,64] shared by every prediction
    returns:
        images: nominal unit RGB [B,3,384,384] keyed by the paths taken from the donor
    """
    local = [center(x, model.stride) for model, x in zip(models, frames, strict=True)]
    fixed = isinstance(models[0], Bridge)
    if fixed:
        if not all(isinstance(m, Bridge) and m.native_skip for m in models):
            raise ValueError("Use one-call predictors with a native skip")
        shared = [center(m.condition(x), 16) for m, x in zip(models, frames, strict=True)]
        skips = [finer(x, m.stride) for m, x in zip(models, local, strict=True)]
    else:
        if not all(isinstance(m, Transport) and not m.native_skip for m in models):
            raise ValueError("Use iterative predictors without a native skip")
        shared = [m.guidance(center(m.context(x), 16)) for m, x in zip(models, frames, strict=True)]
        bases = [center(m.base(x), 8) for m, x in zip(models, frames, strict=True)]
    outputs = {}
    for a, b in itertools.product(range(2), repeat=2):
        model = models[a]
        if fixed:
            features = model.project(local[a], shared[b], noise)
            raw = features[:, : 32 + model.extra_channels]
        else:
            raw = model.sample(bases[a], shared[b], noise)
        for c in range(2 if fixed else 1):
            branch = models[c] if fixed else model
            inputs = torch.cat([raw, skips[c]], 1) if fixed else raw
            rgb = branch.rgb(inputs.contiguous(memory_format=torch.channels_last))
            fields = [
                k for k, value in zip(("base", "context", "skip"), (a, b, c), strict=True) if value
            ]
            outputs["+".join(fields) or "none"] = rgb[:, :, 64:-64, 64:-64] * 0.5 + 0.5
    return outputs


@torch.inference_mode()
def check(path: Path, package: Path, count: int, batch: int) -> dict:
    """Use the first calibration checks with matched per-image draws and verify both endpoints."""
    child = restore(path)
    info = description(path)
    fit = info["fit"]
    with package.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != fit["decoder_sha256"]:
            raise ValueError("The donor package changed")
    parent = TaigaDecoder(package, device="cpu", dtype=torch.float32).model
    if child.source == parent.source or fit["donor"] != parent.source:
        raise ValueError(info)
    if min(batch, count) < 1 or count > fit["check_count"] or fit["fit_count"] != 512:
        raise ValueError("Use at most the 64 training calibration checks")
    models = [
        m.eval().requires_grad_(False).to(memory_format=torch.channels_last)
        for m in [child, parent]
    ]
    for field in ("std", "center", "scale"):
        torch.testing.assert_close(getattr(child, field), getattr(parent, field))
    if child.noise != parent.noise or child.noise != 1.0:
        raise ValueError("Use unit noise in both paths")
    data = TRAINING_DATA_DIRECTORY
    codes = [
        np.load(data / "taiga_4klsdb_20k" / f"{m.source}_000.npy", mmap_mode="r") for m in models
    ]
    rgb = np.load(data / "rgb_4klsdb_20k/000.npy", mmap_mode="r")
    seed = 2917
    random = torch.Generator(device="cpu").manual_seed(seed)
    values = {}
    for start in range(512, 512 + count, batch):
        rows = slice(start, min(512 + count, start + batch))
        frames = [
            torch.tensor(x[rows], dtype=torch.float32).contiguous(memory_format=torch.channels_last)
            for x in codes
        ]
        target = torch.tensor(rgb[rows, 320:704, 320:704], dtype=torch.float32).movedim(-1, 1) / 255
        noise = torch.randn((len(target), 32, 64, 64), generator=random)
        images = swaps(models, frames, noise)
        if start == 512:
            for m, x, label in zip(models, frames, ("none", list(images)[-1]), strict=True):
                if m is child:
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(seed)
                        pred = child.decode_crop(
                            center(x, m.stride), x, torch.full((len(x), 2), 256, dtype=torch.long)
                        )
                elif isinstance(m, Bridge):
                    pred = m.predict(center(x, m.stride), center(m.condition(x), 16), noise)
                else:
                    field = m.guidance(center(m.context(x), 16))
                    generated = m.sample(center(m.base(x), 8), field, noise)
                    pred = m.rgb(generated.contiguous(memory_format=torch.channels_last))
                torch.testing.assert_close(
                    images[label], pred[:, :, 64:-64, 64:-64] * 0.5 + 0.5, rtol=0, atol=0
                )
        for name, image in images.items():
            values.setdefault(name, []).append(scores(image, target).double())
    summaries = {}
    before = torch.cat(values["none"])
    for name, measurements in values.items():
        rows = torch.cat(measurements)
        change = rows - before
        if len(rows) != count or not torch.isfinite(rows).all():
            raise ValueError(rows)
        summaries[name] = dict(
            psnr=float(rows[:, 0].mean()),
            bias=float(rows[:, 1].mean()),
            delta=float(change[:, 0].mean()),
            se=float(change[:, 0].std() / count**0.5) if count > 1 else None,
            win=float((change[:, 0] > 0).double().mean()),
        )
    return dict(
        source=child.source,
        effort=info["effort"],
        donor=fit["donor_run"],
        initial=path.name,
        count=count,
        seed=seed,
        results=summaries,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = check(args.initial, args.package, args.count, args.batch)
    content = json.dumps(result, indent=2, allow_nan=False)
    if args.write:
        if args.count != 64:
            raise ValueError("Save a complete set")
        folder = ROOT / "transfer"
        folder.mkdir(exist_ok=True, parents=True)
        output = folder / f"{result['source']}_{result['effort']}_paths.json"
        output.write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
