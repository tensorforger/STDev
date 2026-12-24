"""Compare tiled host offload with complete stochastic decoder calls on odd tile counts."""

import sys

import torch
from torch import nn

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.streamed import decode_streamed
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from interface import Plan


@torch.inference_mode()
def check(source: str, flow: bool, original: bool) -> float:
    settings = dict(width=64, context=64, depth=10, hidden=128, readout="medium")
    if original:
        backend = "transport_v2" if flow else "bridge_v1"
        model = Plan(
            9981, source, "projection checks", architecture=backend, network=dict(readout="medium")
        ).build()
        if flow:
            model.calls = 2
    else:
        model = Transport(source, calls=2, **settings) if flow else Bridge(source, **settings)
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)) and module.weight.abs().max() == 0:
                module.weight.normal_(0, 0.025)
    model.eval().to(memory_format=torch.channels_last)
    maximum = 0.0
    shapes = (
        [(1, 160, 240)] if original else [(2, 272, 368), (1, 64, 96), (1, 512, 256), (1, 192, 528)]
    )
    for batch, height, width in shapes:
        inputs = torch.randn(
            batch, 24 if source == "h3" else 32, height // model.stride, width // model.stride
        )
        noise = torch.randn(batch, 32, height // 8, width // 8)
        reference = model.decode(inputs, noise=noise)
        expected_noise = noise.clone()
        expected_input = inputs.clone()
        for host_state, group in ((False, 4), (True, 4), (True, 2)):
            result = decode_streamed(
                model, inputs, 128, "cpu", noise, group=group, host_state=host_state
            )
            maximum = max(maximum, (result - reference).abs().max().item())
            torch.testing.assert_close(reference, result, rtol=2e-5, atol=5e-6)
            torch.testing.assert_close(expected_input, inputs, rtol=0, atol=0)
            torch.testing.assert_close(expected_noise, noise, rtol=0, atol=0)
    return maximum


def main() -> None:
    torch.set_num_threads(12)
    torch.manual_seed(8311)
    for original in (False, True):
        for source in ("h3", "flux"):
            for flow in (False, True):
                print(source, flow, original, check(source, flow, original), flush=True)


if __name__ == "__main__":
    main()
