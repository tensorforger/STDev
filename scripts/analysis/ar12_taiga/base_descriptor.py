"""Check if a short full-image descriptor can correct base errors before RGB tuning."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from stdev.paths import REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.bridge import Bridge, frame_statistics
from stdev.pipelines.taiga.transport import Transport
from stdev.vaes.taiga import TaigaDecoder

sys.path[:0] = [str(Path(__file__).parent), str(REPOSITORY_ROOT / "scripts/pipelines/taiga")]
from direct_transfer import batches
from frame_fit import calibration, targets
from transfer_paths import ROOT, center, description, restore, scores


def correct(values: Tensor, params: Tensor, affine: bool) -> Tensor:
    """Adjust [B,32*phases,H,W] packed bases with [B,96] gain, bias and bias-only estimates."""
    gain, bias, plain = params.chunk(3, 1)
    f = values.shape[1] // 32
    offsets = (bias if affine else plain).repeat_interleave(f, 1)[:, :, None, None]
    if affine:
        return values * (1 + gain.repeat_interleave(f, 1)[:, :, None, None]) + offsets
    return values + offsets


@torch.inference_mode()
def estimate(initial: Path, package: Path, first: int, count: int) -> dict:
    """Compare fitted corrections to the local initialization and non-deployable donor controls."""
    fit = description(initial)["fit"]
    with package.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != fit["decoder_sha256"]:
            raise ValueError("Wrong donor")
    teacher = TaigaDecoder(package, device="cpu", dtype=torch.float32).model.eval()
    model = restore(initial).eval().requires_grad_(False)
    if not isinstance(model, (Bridge, Transport)) or fit["fit_count"] != 512 or first < 512:
        raise ValueError(fit)
    folder = TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k"
    arrays = [np.load(folder / f"{m.source}_000.npy", mmap_mode="r") for m in (model, teacher)]
    rgb = np.load(TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k/000.npy", mmap_mode="r")
    if count < 1 or first + count > 613:
        raise ValueError("Use the 101 screened training checks")
    fits = [
        (frame_statistics(x), targets(model, teacher, x, y))
        for x, y in batches(*arrays, 0, 512, torch.device("cpu"))
    ]
    features, desired = [torch.cat(v) for v in zip(*fits, strict=True)]
    channels = model.align.in_channels
    linear = calibration(features[:, :channels], desired)
    all_features = calibration(features, desired)
    model.to(memory_format=torch.channels_last)
    teacher.to(memory_format=torch.channels_last)
    seed = 2917 + first - 512
    generator = torch.Generator(device="cpu").manual_seed(seed)
    stats = {}
    for begin in range(first, first + count, 2):
        row = slice(begin, min(first + count, begin + 2))
        x, y = [
            torch.tensor(array[row], dtype=torch.float32).contiguous(
                memory_format=torch.channels_last
            )
            for array in arrays
        ]
        target = torch.tensor(rgb[row, 320:704, 320:704], dtype=torch.float32).movedim(-1, 1) / 255
        noise = torch.randn(len(x), 32, 64, 64, generator=generator)
        z = frame_statistics(x)
        exact = targets(model, teacher, x, y)
        learned = all_features(z)
        configs = {
            "local": None,
            "mean": linear(z[:, :channels]),
            "moments": learned,
            "moments_affine": learned,
            "oracle": exact,
            "oracle_affine": exact,
        }
        if isinstance(model, Bridge):
            grid = center(model.condition(x), 16)
            local = center(x, model.stride)
        else:
            shared = model.guidance(center(model.context(x), 16))
        for name, p in configs.items():

            def adjust(layer: nn.Module, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
                """Apply a constant affine to [B,32*phases,H,W] from the same full input."""
                return correct(out, p, name.endswith("affine"))

            hook = model.align.register_forward_hook(adjust) if p is not None else None
            try:
                if isinstance(model, Bridge):
                    result = model.predict(local, grid, noise)
                else:
                    generated = model.sample(center(model.base(x), 8), shared, noise)
                    result = model.rgb(generated.contiguous(memory_format=torch.channels_last))
            finally:
                if hook:
                    hook.remove()
            metrics = scores(result[:, :, 64:-64, 64:-64] * 0.5 + 0.5, target)
            stats.setdefault(name, []).append(metrics.double())
    comparison = {}
    before = torch.cat(stats["local"])
    for name, outputs in stats.items():
        values = torch.cat(outputs)
        delta = values[:, 0] - before[:, 0]
        if not torch.isfinite(values).all():
            raise ValueError(name)
        comparison[name] = dict(
            psnr=float(values[:, 0].mean()),
            bias=float(values[:, 1].mean()),
            delta=float(delta.mean()),
            se=float(delta.std() / len(delta) ** 0.5) if count > 1 else None,
            win=float((delta > 0).double().mean()),
        )
    return dict(
        source=model.source,
        effort=description(initial)["effort"],
        initial=initial.name,
        seed=seed,
        first=first,
        count=count,
        results=comparison,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--first", type=int, default=512)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = estimate(args.initial, args.package, args.first, args.count)
    content = json.dumps(result, allow_nan=False, indent=2)
    if args.write:
        folder = ROOT / "transfer"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{result['source']}_{result['effort']}_descriptor_{args.first}_{args.count}.json"
        (folder / name).write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
