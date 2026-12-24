"""Verify both endpoints and the RGB gradient routing of the joint flow training path."""

import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from interface import Plan
from joint_v1 import JointBatch, reconstruct


def check(source: str) -> None:
    trial = Plan(
        9949,
        source,
        "endpoint verification",
        architecture="transport_v2",
        trainer="joint_v1",
        network=dict(readout="medium", calls=1),
        options=dict(gradient_calls=1),
    )
    model = trial.build().eval()
    stride = model.stride
    full = torch.randn(1, 24 if source == "h3" else 32, 64 // stride, 128 // stride).half()
    means = torch.randn(1, 32, 8, 16).half() * 0.25
    rgb = torch.zeros(1, 64, 128, 3, dtype=torch.uint8)
    batch = JointBatch(means, full, torch.zeros(1, 2, dtype=torch.long), rgb)
    noise = torch.randn_like(means, dtype=torch.float32)
    with torch.no_grad():
        clean = model.rgb(means.float())
        noisy = model.decode(full.float(), noise=noise) * 2 - 1
        zero, _ = reconstruct(model, batch, torch.zeros(1), noise, 0.25)
        one, _ = reconstruct(model, batch, torch.ones(1), noise, 0.25)
        torch.testing.assert_close(zero, clean, rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(one, noisy, rtol=1e-4, atol=2e-5)
    grads = []
    parameters = (model.predictor.output.weight, model.rgb[0].weight)
    for gain in (0.0, 0.25, 1.0):
        pixels, velocity = reconstruct(model, batch, torch.tensor([0.6]), noise, gain)
        loss = pixels.square().mean()
        grads.append(torch.autograd.grad(loss, parameters, retain_graph=gain == 1.0))
    torch.testing.assert_close(grads[0][0], torch.zeros_like(grads[0][0]))
    torch.testing.assert_close(grads[1][0], grads[2][0] * 0.25)
    assert grads[2][0].norm().item() > 1e-6 and grads[2][1].norm().item() > 1e-6
    torch.testing.assert_close(grads[0][1], grads[2][1])
    (loss + 0.2 * velocity).backward()
    assert all(
        parameter.grad is not None and parameter.grad.isfinite().all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(
        source,
        "errors",
        (zero - clean).abs().max().item(),
        (one - noisy).abs().max().item(),
        "gradient norms",
        [(round(x.norm().item(), 7), round(y.norm().item(), 7)) for x, y in grads],
        flush=True,
    )


def main() -> None:
    torch.set_num_threads(10)
    torch.manual_seed(4471)
    for source in ("h3", "flux"):
        check(source)


if __name__ == "__main__":
    main()
