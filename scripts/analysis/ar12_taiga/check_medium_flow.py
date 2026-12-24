"""Verify the High-to-Medium readout switch and screen graph latency on training means."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.streamed import decode_streamed
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_compact import PHASE, Plan, inputs, load_run, timing

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "readout"


def medium(parent: Plan, calls: int) -> Plan:
    """Load the frozen posterior alignment and flow as the new Medium predictor."""
    settings = dict(parent.options, gradient_calls=1, replace_high=True)
    architecture = dict(parent.network, readout="medium", native_skip=False, calls=calls)
    return replace(
        parent,
        number=9200 + parent.number,
        effort="medium",
        label="Flow + WiT",
        initial=parent.number,
        architecture="transport_v5",
        network=architecture,
        options=settings,
    )


def cpu(parent: Plan) -> None:
    """Verify predictor preservation and gradients, and compare tiled paths on a non-square crop."""
    trial = medium(parent, 2)
    model = trial.build().to(memory_format=torch.channels_last)
    source = load_file(parent.output() / "checkpoints" / "model.safetensors")
    state = model.state_dict()
    for key, tensor in source.items():
        if not key.startswith("rgb."):
            torch.testing.assert_close(state[key], tensor, rtol=0, atol=0)
    del source, state
    stride = model.stride
    codes = inputs(parent)[:1, :, : 192 // stride, : 320 // stride].contiguous(
        memory_format=torch.channels_last
    )
    origins = torch.zeros(1, 2, dtype=torch.long)
    local = codes[:, :, : 128 // stride, : 128 // stride].contiguous(
        memory_format=torch.channels_last
    )
    prediction = model.decode_crop(local, codes, origins)
    prediction.float().abs().mean().backward()
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if parameter.requires_grad and (gradient is None or not gradient.isfinite().all()):
            raise ValueError(name)
    for module in (model.predictor, model.rgb):
        if not any(
            parameter.grad is not None and parameter.grad.abs().amax() > 0
            for parameter in module.parameters()
        ):
            raise ValueError("No signal across the readout boundary")
    model.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        noise = torch.randn(1, 32, 24, 40)
        full = model.decode(codes, noise=noise)
        tiled = model.decode(codes, core=128, noise=noise)
        streamed = decode_streamed(model, codes, 128, "cpu", noise)
        for sample in (tiled, streamed):
            torch.testing.assert_close(full, sample, atol=3e-5, rtol=2e-5)
        print(
            parent.source,
            tuple(prediction.shape),
            float((full - tiled).abs().max()),
            float((full - streamed).abs().max()),
            flush=True,
        )


@torch.inference_mode()
def gpu(parent: Plan) -> None:
    """Screen fixed-weight fused inference at one, two, three and four calls on a single device."""
    from stdev.pipelines.taiga.accelerated import capture_optimized

    frames = inputs(parent)
    sample = frames[:1].cuda()
    network = (
        medium(parent, 2)
        .build()
        .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        .eval()
        .requires_grad_(False)
    )
    if not isinstance(network, Transport):
        raise TypeError(type(network))
    records = {}
    for calls in (1, 2, 3, 4):
        network.calls = calls
        field = torch.randn(1, 32, 128, 128, device="cuda")
        reference = network.decode(sample, noise=field)
        fused = capture_optimized(network, sample)
        delta = 255 * (fused(sample, noise=field) - reference)
        error = delta.square().mean().sqrt()
        if not error.isfinite() or error.item() > 2:
            raise ValueError(error)
        eager = timing(network.decode, frames, False)
        graph = timing(fused, frames, False)
        record = dict(eager=eager, graph=graph, pool_mib=fused.pool_bytes / 2**20, rms=error.item())
        records[str(calls)] = record
        print(
            parent.source,
            calls,
            eager["latency_ms"],
            graph["latency_ms"],
            record["rms"],
            flush=True,
        )
        del fused
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / f"timing_{parent.number:04d}.json").open("x") as stream:
        stream.write(json.dumps(records, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("numbers", type=int, nargs="+")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4 if args.gpu else 10)
    torch.manual_seed(129)
    for number in args.numbers:
        parent = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
        if args.gpu:
            gpu(parent)
        else:
            cpu(parent)


if __name__ == "__main__":
    main()
