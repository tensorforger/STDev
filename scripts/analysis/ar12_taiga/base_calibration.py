"""Weight spatial averages in the initial regression of a Taiga flow baseline."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.alignment import ContextAlignment
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.transport import Transport
from stdev.vaes.taiga import TaigaDecoder

sys.path[:0] = [str(Path(__file__).parent), str(REPOSITORY_ROOT / "scripts/pipelines/taiga")]
from direct_transfer import batches, select
from transfer_paths import ROOT, center, description, restore, scores

WEIGHTS = {
    "point": (0, 0),
    "frame4": (4, 0),
    "frame16": (16, 0),
    "region4": (0, 4),
    "region16": (0, 16),
    "both": (4, 4),
}


def averages(fit: ContextAlignment, patches: Tensor, targets: Tensor, size: int) -> None:
    """Accumulate average inputs [B,9C,H,W] and outputs [B,D,H,W] per non-overlapping size² area."""
    features, responses = [
        functional.avg_pool2d(t, size).movedim(1, -1).flatten(0, 2) for t in (patches, targets)
    ]
    x = functional.pad(features, (0, 1), value=1).double()
    fit.products.addmm_(x.T, torch.cat([x, responses.double()], dim=1))


def maps(
    model: Bridge | Transport,
    donor: Bridge | Transport,
    native: np.ndarray,
    other: np.ndarray,
    count: int,
) -> dict[str, tuple[Tensor, Tensor]]:
    """Regress [B,C,H/s,W/s] means onto packed donor bases, returning 3×3 weights and biases."""
    channels = model.align.in_channels
    point, frame, region, merged = [
        ContextAlignment(channels, model.align.out_channels) for _ in range(4)
    ]
    for x, y in batches(native, other, 0, count, torch.device("cpu")):
        raw = functional.pixel_shuffle(donor.align(y), donor.stride // 8)
        targets = functional.pixel_unshuffle(raw, model.stride // 8)
        point.add(x, select(targets, 3))
        patches = functional.unfold(x, 3, padding=1).view(len(x), 9 * channels, *x.shape[2:])
        averages(frame, patches, targets, x.shape[-1])
        averages(region, patches, targets, 64 // model.stride)

    def norm(f: ContextAlignment) -> Tensor:
        """Mean sufficient statistics shaped [9C+1,9C+1+D]."""
        return f.products / f.products[-1, f.dimension - 1]

    outputs = {}
    for name, (a, b) in WEIGHTS.items():
        merged.products = (norm(point) + a * norm(frame) + b * norm(region)) * count
        w, bias, _ = merged.solve(1e-5 / (1 + a + b))
        outputs[name] = (w, bias)
    torch.testing.assert_close(outputs["point"][0], model.align.weight, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(outputs["point"][1], model.align.bias, atol=2e-5, rtol=2e-5)
    outputs["point"] = (model.align.weight.clone(), model.align.bias.clone())
    return outputs


@torch.inference_mode()
def compare(initial: Path, package: Path, count: int, first: int, batch: int) -> dict:
    """Screen on calibration checks or on an additional slice of training images."""
    info = description(initial)
    fit = info["fit"]
    if first < fit["fit_count"] or count < 1 or batch < 1 or fit["fit_count"] != 512:
        raise ValueError((first, count, batch))
    with package.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != fit["decoder_sha256"]:
            raise ValueError("Donor digest mismatch")
    model = restore(initial).eval().requires_grad_(False)
    donor = TaigaDecoder(package, device="cpu", dtype=torch.float32).model.eval()
    if (
        not isinstance(model, (Bridge, Transport))
        or model.source == donor.source
        or model.noise != 1
    ):
        raise ValueError(info)
    spatial = TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k"
    native, other = [
        np.load(spatial / f"{s}_000.npy", mmap_mode="r") for s in (model.source, donor.source)
    ]
    truth = np.load(TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k/000.npy", mmap_mode="r")
    if first + count > min(len(native), len(other), len(truth)):
        raise ValueError("Not enough training inputs")
    variants = maps(model, donor, native, other, fit["fit_count"])
    model.to(memory_format=torch.channels_last)
    donor.to(memory_format=torch.channels_last)
    seed = 2917 + first - 512
    random = torch.Generator(device="cpu").manual_seed(seed)
    values = {key: [] for key in variants}
    errors = {key: [] for key in variants}
    for start in range(first, first + count, batch):
        indexes = slice(start, min(first + count, start + batch))
        x, y = [
            torch.tensor(z[indexes], dtype=torch.float32).contiguous(
                memory_format=torch.channels_last
            )
            for z in (native, other)
        ]
        target = (
            torch.tensor(truth[indexes, 320:704, 320:704], dtype=torch.float32).movedim(-1, 1) / 255
        )
        reference = functional.pixel_shuffle(donor.align(y), donor.stride // 8)
        noise = torch.randn((len(x), 32, 64, 64), generator=random)
        if isinstance(model, Bridge):
            grid = center(model.condition(x), 16)
            local = center(x, model.stride)
        else:
            shared = model.guidance(center(model.context(x), 16))
        for name, (weight, bias) in variants.items():
            model.align.weight.copy_(weight)
            model.align.bias.copy_(bias)
            base = functional.pixel_shuffle(model.align(x), model.stride // 8)
            residual = base - reference
            errors[name].append(
                torch.stack(
                    [
                        r.square().mean((1, 2, 3))
                        for r in (
                            residual,
                            residual.mean((2, 3), keepdim=True),
                            functional.avg_pool2d(residual, 8),
                        )
                    ],
                    dim=-1,
                )
            )
            if isinstance(model, Bridge):
                pred = model.predict(local, grid, noise)
            else:
                sample = model.sample(center(base, 8), shared, noise)
                pred = model.rgb(sample.contiguous(memory_format=torch.channels_last))
            values[name].append(scores(pred[:, :, 64:-64, 64:-64] * 0.5 + 0.5, target).double())
    baseline = torch.cat(values["point"])
    output = {}
    for name, record in values.items():
        x = torch.cat(record)
        assert torch.isfinite(x).all()
        d = x[:, 0] - baseline[:, 0]
        summary = torch.cat(errors[name]).mean(0).sqrt().tolist()
        output[name] = dict(
            psnr=float(x[:, 0].mean()),
            color=float(x[:, 1].mean()),
            delta=float(d.mean()),
            se=float(d.std() / len(d) ** 0.5) if count > 1 else None,
            wins=int((d > 0).sum()),
            point=summary[0],
            frame=summary[1],
            region=summary[2],
        )
    return dict(
        source=model.source,
        effort=info["effort"],
        seed=seed,
        first=first,
        count=count,
        initial=initial.name,
        results=output,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--first", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    summary = compare(args.initial, args.package, args.count, args.first, args.batch)
    content = json.dumps(summary, indent=2, allow_nan=False)
    if args.write:
        folder = ROOT / "transfer"
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / f"{summary['source']}_{summary['effort']}_base_{args.first}_{args.count}.json"
        p.write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
