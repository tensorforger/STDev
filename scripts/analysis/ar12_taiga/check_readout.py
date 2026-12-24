"""Test whether one-step and four-step Taiga predictors still share an RGB representation."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor, nn
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from bridge_v1 import transfer_readout
from gradient_probe import pairs
from noise_response import load

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "readout"


def compare(prediction: Tensor, truth: Tensor, perceptual: nn.Module) -> Tensor:
    """Signed [B,3,H,W] RGB to [B,5] PSNR, pixel MAE, color bias, gradient ratio and VGG LPIPS."""
    values = prediction.float().clamp(-1, 1)
    residual = values - truth
    psnr = -10 * (residual.square().mean((1, 2, 3)) / 4).log10()
    mae = 127.5 * residual.abs().mean((1, 2, 3))
    bias = 127.5 * residual.mean((2, 3)).abs().mean(1)
    gradient = (
        values.diff(dim=3).square().mean((1, 2, 3))
        / truth.diff(dim=3).square().mean((1, 2, 3)).clamp_min(1e-8)
    ).sqrt()
    lpips = perceptual(values, truth).flatten()
    return torch.stack([psnr, mae, bias, gradient, lpips], 1)


def metrics(readout: nn.Module, features: Tensor, truth: Tensor, perceptual: nn.Module) -> Tensor:
    """[B,32,48,48] raw means to [B,5] measurements on the centered 256² signed RGB [B,3,256,256]."""
    values = features.bfloat16().contiguous(memory_format=torch.channels_last)
    return compare(readout(values)[:, :, 64:320, 64:320], truth, perceptual)


@torch.inference_mode()
def check(large: int, small: int, count: int, batch: int, start: int, seed: int) -> None:
    """Keep source means, supervision, texture noise and 64-pixel context identical across readouts."""
    flow = load(large, "model")
    bridge = load(small, "model")
    if not isinstance(flow, Transport) or not isinstance(bridge, Bridge):
        raise ValueError("Specify a flow and a single-call decoder")
    if (
        flow.source != bridge.source
        or flow.readout != "high"
        or bridge.readout != "medium"
        or bridge.extra_channels
        or bridge.native_skip
    ):
        raise ValueError("Use same-source parents with the original 32-channel WiT input")
    donor = Transport(flow.source, readout="medium", depth=1, width=64, hidden=128, context=64)
    transfer_readout(donor)
    pretrained = (
        donor.rgb.eval()
        .requires_grad_(False)
        .to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    )
    perceptual = _LPIPS(net="vgg").eval().requires_grad_(False)
    del donor
    rng = torch.Generator().manual_seed(seed)
    accumulated = defaultdict(list)
    for offset in range(start, start + count, batch):
        truth, _, frame, _ = pairs(flow.source, offset, batch, torch.device("cpu"))
        noise = torch.randn(batch, 32, 48, 48, generator=rng)
        local = frame[
            :, :, 320 // flow.stride : 704 // flow.stride, 320 // flow.stride : 704 // flow.stride
        ].contiguous(memory_format=torch.channels_last)
        field = bridge.condition(frame)[:, :, 20:44, 20:44].contiguous(
            memory_format=torch.channels_last
        )
        raw = bridge.project(local, field, noise)
        for name, readout in (("joint", bridge.rgb), ("initial", pretrained)):
            accumulated["bridge_" + name].append(metrics(readout, raw, truth, perceptual))
        base = flow.base(frame)[:, :, 40:88, 40:88].contiguous(memory_format=torch.channels_last)
        context = flow.context(frame)[:, :, 20:44, 20:44].contiguous(
            memory_format=torch.channels_last
        )
        shared = flow.guidance(context)
        for calls in (1, 2, 4):
            flow.calls = calls
            state = flow.sample(base, shared, noise)
            for name, readout in (
                ("joint", flow.rgb),
                ("initial", pretrained),
                ("bridge", bridge.rgb),
            ):
                features = flow.readout_inputs(local, state) if name == "joint" else state
                accumulated[f"flow{calls}_{name}"].append(
                    metrics(readout, features, truth, perceptual)
                )
    keys = ["psnr", "mae", "bias", "gradient", "lpips"]
    results = {}
    for key, rows in accumulated.items():
        tensor = torch.cat(rows, 0)
        if tensor.shape != (count, 5) or not torch.isfinite(tensor).all():
            raise ValueError(key)
        results[key] = dict(zip(keys, tensor.mean(0).tolist(), strict=True))
        print(flow.source, key, *(f"{v:.4f}" for v in results[key].values()), flush=True)
    report = dict(
        flow=large,
        bridge=small,
        source=flow.source,
        seed=seed,
        count=count,
        start=start,
        batch=batch,
        shift=flow.shift,
        correction=flow.correction,
        results=results,
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    name = f"{large:04d}_{small:04d}_{count}_{start}.json"
    with (OUTPUT / name).open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("flow", type=int)
    parser.add_argument("bridge", type=int)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--start", type=int, default=384)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=40167)
    args = parser.parse_args()
    if min(args.batch, args.count) < 1 or args.count % args.batch:
        raise ValueError("Choose whole batches")
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.set_num_threads(args.threads)
    check(args.flow, args.bridge, args.count, args.batch, args.start, args.seed)


if __name__ == "__main__":
    main()
