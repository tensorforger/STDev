"""Validate flow inference, conditioning, halo and the middle layers of a trained translator."""

import argparse
import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.ayvae.translator import align
from stdev.pipelines.flux2.model import shift_sigmas
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from transport_v1 import initialize_flow, original


def compare(source: str, variant: str) -> None:
    config, _, calibration = original(source, variant)
    model = Transport(
        source,
        readout="medium",
        width=config["width"],
        depth=config["depth"],
        hidden=config["mlp_hidden"],
        context=config["source_encoder_width"],
        context_depth=config["source_encoder_blocks"],
    )
    initialize_flow(model, variant)
    model.eval().to(memory_format=torch.channels_last)
    stride = model.stride
    codes = torch.randn(1, 24 if source == "h3" else 32, 128 // stride, 192 // stride)
    base = align(codes, calibration)
    noise = torch.randn_like(base)
    zeros = torch.zeros(1)
    times = shift_sigmas(torch.linspace(1, 0, 5), 1.25)
    state = noise
    previous = None
    interval = 1.0
    for t, delta in zip(times[:-1], times.diff(), strict=True):
        velocity = model.predictor(state, t.reshape(1), codes, base, zeros, zeros.bool(), zeros + 1)
        update = (
            velocity
            if previous is None
            else velocity + 0.55 * (delta / interval) * (velocity - previous)
        )
        state = state + delta * update
        previous, interval = velocity, delta
    truth = (base + state * calibration["std"]) * calibration["scale"] + calibration["center"]
    frame = model.context(codes)
    actual = model.sample(model.base(codes), model.guidance(frame), noise)
    print(source, variant, "raw mean discrepancy", float((truth - actual).abs().max()), flush=True)
    torch.testing.assert_close(actual, truth, rtol=2e-4, atol=2e-4)


def geometry(source: str) -> None:
    model = Transport(
        source,
        readout="medium",
        width=64,
        depth=4,
        hidden=128,
        context=64,
        context_depth=1,
        condition_width=64,
        calls=2,
    )
    model.eval().to(memory_format=torch.channels_last)
    for block in model.predictor.blocks:
        block.modulation[1].weight.normal_(0, 0.1)
    model.predictor.output.weight.normal_(0, 0.05)
    codes = torch.randn(1, 24 if source == "h3" else 32, 688 // model.stride, 784 // model.stride)
    noise = torch.randn(1, 32, 86, 98)
    reference = model.decode(codes, noise=noise)
    stitched = model.decode(codes, core=256, noise=noise, group=2)
    print(
        source, "stitched output discrepancy", float((reference - stitched).abs().max()), flush=True
    )
    torch.testing.assert_close(stitched, reference, rtol=2e-4, atol=2e-4)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true")
    options = parser.parse_args()
    torch.manual_seed(582)
    torch.set_num_threads(6)
    for source in ("h3", "flux"):
        compare(source, "base")
        geometry(source)
    if options.large:
        compare("flux", "quality")


if __name__ == "__main__":
    main()
