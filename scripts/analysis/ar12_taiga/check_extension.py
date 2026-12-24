"""Check preservation, gradient flow and tiled equivalence of a widened one-call decoder."""

import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.taiga.streamed import decode_streamed

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from interface import Plan


def check(source: str, parent: int) -> None:
    """Test the actual trained initialization and a perturbed RGB route for one encoder."""
    options = dict(number=9998, source=source, label="readout extension", initial=parent)
    baseline = (
        Plan(**options, architecture="bridge_v1")
        .build()
        .eval()
        .to(memory_format=torch.channels_last)
    )
    plan = Plan(
        **options, architecture="bridge_v2", network=dict(extra_channels=64, native_skip=True)
    )
    model = plan.build().eval().to(memory_format=torch.channels_last)
    stride = model.stride
    channels = model.align.in_channels
    inputs = torch.randn(1, channels, 160 // stride, 240 // stride).contiguous(
        memory_format=torch.channels_last
    )
    noise = torch.randn(1, 32, 160 // 8, 240 // 8)
    with torch.no_grad():
        reference = baseline.decode(inputs, noise=noise)
        output = model.decode(inputs, noise=noise)
        discrepancy = (reference - output).abs().max().item()
        torch.testing.assert_close(output, reference, rtol=2e-5, atol=5e-6)
        del baseline
        for layer in (model.rgb[0], model.rgb.condition):
            layer.weight[:, 32:].normal_(0, 0.003)
    model.predict(inputs, model.condition(inputs), noise).square().mean().backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not parameter.grad.isfinite().all():
            raise RuntimeError(f"Bad gradient for {name}")
    for grad in (
        model.end.weight.grad[32:],
        model.rgb[0].weight.grad[:, 32:],
        model.rgb.condition.weight.grad[:, 32:],
    ):
        if not grad.abs().max().item():
            raise RuntimeError("Disconnected RGB route")
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        inputs = torch.randn(1, channels, 384 // stride, 528 // stride)
        noise = torch.randn(1, 32, 384 // 8, 528 // 8)
        reference = model.decode(inputs, noise=noise)
        tiled = model.decode(inputs, core=192, noise=noise)
        streamed = decode_streamed(model, inputs, 192, "cpu", noise)
        for result in (tiled, streamed):
            torch.testing.assert_close(result, reference, rtol=2e-5, atol=5e-6)
        print(
            source,
            dict(
                initial=discrepancy,
                tiled=(tiled - reference).abs().max().item(),
                offload=(streamed - reference).abs().max().item(),
            ),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(12)
    torch.manual_seed(93218)
    check("h3", 32)
    check("flux", 33)
