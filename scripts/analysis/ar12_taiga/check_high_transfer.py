"""Verify transfer into unseen layouts and compare the starting point on independent crops."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
)
from stdev.pipelines.taiga.direct import LatentSpace
from stdev.pipelines.taiga.streamed import decode_streamed
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
from adapt import TrainableFlow, description, restore
from initialize import OUTPUT, calibrate, construct
from initialize_high import NETWORK, context_fit, pack, transplant
from transport_v1 import initialize_flow

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "adaptation"


def synthetic(space: LatentSpace, donor: str) -> None:
    """Check a known affine function in arbitrary layouts, including non-square tiling and backprop."""
    network = dict(readout="medium", width=64, context=64, depth=4, hidden=128, calls=2)
    parent = Transport(donor, **network)
    parent.center.normal_(0, 0.1)
    parent.scale.uniform_(0.5, 1.5)
    child = construct(dict(space=asdict(space), effort="medium", network=network))
    assert isinstance(child, TrainableFlow)
    factor = space.stride // 8
    native = torch.randn(80, space.channels, 224 // space.stride, 288 // space.stride)
    kernel = torch.randn(32 * factor * factor, space.channels, 3, 3) * 0.01
    raw = functional.pixel_shuffle(functional.conv2d(native, kernel, padding=1), factor)
    packed = pack(native, space)
    reference = functional.conv2d(
        packed,
        torch.randn(parent.predictor.source_encoder.input_conv.in_channels, packed.shape[1], 1, 1)
        * 0.15,
    )
    if parent.stride == 8:
        reference = functional.pixel_shuffle(reference, 2)
    stats, info = calibrate(native.numpy(), raw.numpy(), 72, 8, torch.device("cpu"))
    weight, bias, report = context_fit(
        native.numpy(), space, reference.numpy(), parent, 72, 8, torch.device("cpu")
    )
    assert report["context_r2"] > 0.99999 and info["raw_ay_rmse"] < 1e-4
    stats["std"].fill_(0.5)
    transplant(child, parent, stats, weight, bias)
    child.eval().to(memory_format=torch.channels_last)
    with torch.no_grad():
        sample = native[-2:].contiguous(memory_format=torch.channels_last)
        expected = raw[-2:]
        actual = child.base(sample) * child.scale + child.center
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(
            child.context(sample), parent.context(reference[-2:]), atol=1e-4, rtol=1e-4
        )
        noise = torch.randn_like(actual)
        full = child.decode(sample, noise=noise)
        tiled = child.decode(sample, noise=noise, core=128)
        streamed = decode_streamed(child, sample, 128, "cpu", noise)
        for alternative in (tiled, streamed):
            torch.testing.assert_close(alternative, full, atol=2e-5, rtol=1e-4)
    child.train()
    start = 64 // space.stride
    local = sample[:, :, start : 3 * start, start : 3 * start]
    child.origins = torch.full((len(sample), 2), 64, dtype=torch.long)
    image = child(local, sample)
    child.origins = None
    assert image.shape == (len(sample), 3, 128, 128)
    image.square().mean().backward()
    for name, parameter in child.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and parameter.grad.isfinite().all(), name
        else:
            assert parameter.grad is None
    print(
        space.name, donor, report["context_r2"], float((actual - expected).abs().max()), flush=True
    )


@torch.inference_mode()
def probe(path: Path, count: int) -> None:
    """Compare to source-specific initialization on the same clean full means and fixed-noise crops."""
    loaded = restore(path)
    if not isinstance(loaded, TrainableFlow) or loaded.source not in ("flux", "h3"):
        raise ValueError("Choose one of the two AR12 High transfers")
    source = loaded.source
    matched = Transport(source, **NETWORK)
    initialize_flow(matched)
    folder = BENCHMARK_DATA_DIRECTORY / "taiga_4klsdb_tail"
    rgb = np.load(folder / "rgb.npy", mmap_mode="c")
    codes = np.load(folder / f"{source}.npy", mmap_mode="c")
    if count < 1 or count > len(codes):
        raise ValueError(count)
    settings = description(path)
    result = dict(count=count, seed=81814, fit=settings["fit"], source=source)
    for route, model in (("matched", matched), ("transfer", loaded)):
        model.eval().to(memory_format=torch.channels_last, dtype=torch.bfloat16)
        rows = []
        generator = torch.Generator().manual_seed(result["seed"])
        for first in range(0, count, 4):
            section = slice(first, min(first + 4, count))
            full = torch.from_numpy(codes[section]).to(
                memory_format=torch.channels_last, dtype=torch.bfloat16
            )
            target = (
                torch.from_numpy(rgb[section, 416:608, 416:608]).permute(0, 3, 1, 2).float() / 127.5
                - 1
            )
            base = model.base(full)[:, :, 48:80, 48:80].contiguous(
                memory_format=torch.channels_last
            )
            field = model.context(full)[:, :, 24:40, 24:40].contiguous(
                memory_format=torch.channels_last
            )
            noise = torch.randn(base.shape, generator=generator)
            raw = model.sample(base, model.guidance(field), noise)
            image = (
                model.rgb(raw.to(dtype=full.dtype, memory_format=torch.channels_last))[
                    :, :, 32:-32, 32:-32
                ]
                .float()
                .clamp(-1, 1)
            )
            mse = (image - target).square().mean((1, 2, 3))
            texture = image.diff(dim=-1).square().mean((1, 2, 3))
            original = target.diff(dim=-1).square().mean((1, 2, 3))
            rows.append(torch.stack((10 * (4 / mse).log10(), texture, original)))
        measures = torch.cat(rows, 1)
        if not torch.isfinite(measures).all():
            raise ValueError(route)
        result[route] = dict(
            psnr=measures[0].mean().item(),
            gradient_ratio=(measures[1].sum() / measures[2].sum()).sqrt().item(),
        )
        print(source, route, result[route], flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{path.stem}_{count}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def verify_matched(number: int) -> None:
    """Check a matched initialization against the predictor and readout from its first training stage."""
    plan = load_run(RESEARCH_DIRECTORY / "ar12_taiga" / "runs" / f"run_{number:04d}.py").plan
    tag = "quality_" if plan.options.get("pretrained") == "quality" else ""
    (path,) = OUTPUT.glob(f"taiga_{plan.source}_high_{tag}matched_*.safetensors")
    model = restore(path)
    reference = plan.build()
    actual, expected = model.state_dict(), reference.state_dict()
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        assert torch.equal(value, expected[key]), key
    if plan.trainer == "latent_v1":
        model.rgb.requires_grad_(False)
    else:
        assert model.gradient_calls == reference.gradient_calls == 1
    assert {k for k, v in model.named_parameters() if v.requires_grad} == {
        k for k, v in reference.named_parameters() if v.requires_grad
    }
    print(plan.name, len(actual), "identical tensors and trainable parameter names", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(877)
    torch.set_num_threads(8)
    if args.matched or args.quality:
        if args.files:
            parser.error("Use either a matched initialization or a transfer probe")
        if args.matched:
            for number in (56, 57):
                verify_matched(number)
        if args.quality:
            verify_matched(59)
    elif args.files:
        for path in args.files:
            probe(path, args.count)
    else:
        for channels, stride, donor in [
            (4, 8, "h3"),
            (16, 16, "flux"),
            (24, 8, "flux"),
            (32, 16, "h3"),
        ]:
            synthetic(LatentSpace(f"synthetic_{channels}_{stride}", channels, stride), donor)


if __name__ == "__main__":
    main()
