"""Validate the portable Medium transfer from both released and adapted donors."""

import sys
from dataclasses import asdict

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import REPOSITORY_ROOT, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.direct import LatentSpace
from stdev.pipelines.taiga.streamed import decode_streamed

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
from initialize import TrainableBridge, TrainableFlow, construct
from initialize_medium import from_flow, matched


def check_released(name: str, number: int) -> None:
    """Match every tensor and gradient flag of the initial one-call AR12 decoder."""
    model, settings = matched(name, 12773)
    run = load_run(RESEARCH_DIRECTORY / "ar12_taiga" / "runs" / f"run_{number:04d}.py")
    original = run.plan.build()
    torch.testing.assert_close(model.state_dict(), original.state_dict(), rtol=0, atol=0)
    assert {k for k, p in model.named_parameters() if p.requires_grad} == {
        k for k, p in original.named_parameters() if p.requires_grad
    }
    print(
        name,
        settings["fit"]["translator_sha256"][:12],
        len(model.state_dict()),
        "matching tensors",
        flush=True,
    )


def check_adapted(space: LatentSpace) -> None:
    """Compare the specialized predictor with its dynamic parent at matched times on a new shape."""
    torch.manual_seed(91041)
    network = dict(
        readout="high",
        depth=4,
        width=128,
        hidden=256,
        context=64,
        calls=4,
        shift=1.25,
        correction=0.55,
        noise=1.0,
        native_skip=True,
    )
    prior = dict(space=asdict(space), effort="high", network=network, fit=dict(synthetic=True))
    parent = construct(prior)
    assert isinstance(parent, TrainableFlow)
    parent.eval().to(memory_format=torch.channels_last)
    parent.std.uniform_(0.1, 0.7)
    parent.scale.uniform_(0.9, 1.4)
    parent.center.normal_(0, 0.1)
    for name, parameter in parent.predictor.named_parameters():
        if not parameter.detach().count_nonzero() and parameter.requires_grad:
            parameter.detach().normal_(0, 0.005)
    stride = space.stride
    codes = torch.randn(2, space.channels, 256 // stride, 320 // stride).contiguous(
        memory_format=torch.channels_last
    )
    noise = torch.randn(2, 32, 32, 40)
    for calls in (1, 2):
        child, settings = from_flow(
            parent,
            prior,
            "synthetic",
            91041,
            calls,
            **({"shift": 2 / 3, "correction": 0.86} if calls == 2 else {}),
        )
        child.eval().to(memory_format=torch.channels_last)
        with torch.no_grad():
            parent.calls = calls
            parent.shift = settings["network"].get("shift", 1.25)
            parent.correction = settings["network"].get("correction", 0.55)
            expected = parent.sample(
                parent.base(codes), parent.guidance(parent.context(codes)), noise
            )
            if isinstance(child, TrainableBridge):
                actual = child.project(codes, child.condition(codes), noise)
                torch.testing.assert_close(actual, expected, rtol=3e-5, atol=5e-6)
            else:
                assert isinstance(child, TrainableFlow) and child.calls == calls
                for key, value in parent.state_dict().items():
                    if not key.startswith("rgb."):
                        torch.testing.assert_close(child.state_dict()[key], value, rtol=0, atol=0)
            target = (
                child.rgb(expected.contiguous(memory_format=torch.channels_last)).float() * 0.5
                + 0.5
            )
            full = child.decode(codes, noise=noise)
            tiled = child.decode(codes, noise=noise, core=128)
            offload = decode_streamed(child, codes, 128, "cpu", noise)
            for result in (full, tiled, offload):
                torch.testing.assert_close(target, result, rtol=3e-5, atol=2e-5)
        child.train()
        child.margin = 64
        child.origins = torch.tensor([[64, 64], [64, 64]], dtype=torch.long)
        crop = codes[:, :, 64 // stride : 192 // stride, 64 // stride : 192 // stride]
        prediction = child(crop, codes)
        if prediction.shape != (2, 3, 128, 128):
            raise ValueError(prediction.shape)
        prediction.square().mean().backward()
        for name, parameter in child.named_parameters():
            if parameter.requires_grad and (
                parameter.grad is None or not parameter.grad.isfinite().all()
            ):
                raise ValueError(name)
        print(
            space.name,
            calls,
            "maximum",
            float((target - full).abs().max()),
            float((target - offload).abs().max()),
            flush=True,
        )


def main() -> None:
    torch.set_num_threads(10)
    check_released("h3", 32)
    check_released("flux", 33)
    check_adapted(LatentSpace("custom12", 12, 8))
    check_adapted(LatentSpace("custom48", 48, 16))


if __name__ == "__main__":
    main()
