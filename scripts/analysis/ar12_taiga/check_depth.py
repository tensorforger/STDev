"""Verify shortened flow transfer, RGB skip gradients, tile agreement and portable restoration."""

import argparse
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.paths import DEV_DIRECTORY, REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.depth import distance, sample, select_blocks
from stdev.pipelines.taiga.direct import SPACES
from stdev.pipelines.taiga.gains import apply_gains, fit_gains
from stdev.pipelines.taiga.streamed import decode_streamed

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
sys.path.insert(0, str(Path(__file__).parent))
from adapt import make_plan, restore
from check_compact import PHASE, inputs, load_run
from initialize import construct, write
from shorten import shorten


def portable() -> None:
    """Verify a compact test flow trained on a synthetic code with custom geometry."""
    with (
        tempfile.TemporaryDirectory(dir=TRAINING_DATA_DIRECTORY) as folder,
        tempfile.TemporaryDirectory(dir=DEV_DIRECTORY) as work,
    ):
        native = Path(folder) / "codes.npy"
        np.save(
            native, np.random.default_rng(98).standard_normal((5, 16, 16, 24), dtype=np.float32)
        )
        info = dict(
            space=dict(name="fixture", channels=16, stride=8),
            effort="medium",
            fit=dict(),
            network=dict(readout="medium", calls=2, width=128, depth=4, hidden=512, context=64),
        )
        original = construct(info)
        with torch.no_grad():
            original.rgb.condition.weight.normal_(std=0.03)
            original.predictor.output.weight.normal_(std=0.035)
            for block in original.predictor.blocks:
                block.modulation[1].weight.normal_(std=0.04)
                block.modulation[1].bias.normal_(std=0.2)
        checkpoint = Path(work) / "source.safetensors"
        write(original, checkpoint, info)
        student, spec = shorten(
            checkpoint, native, [3, 2, 1, 0], 2, 2, 128, 2, 716, torch.device("cpu")
        )
        selected = spec["fit"]["pruning"]["indices"]
        assert len(selected) == 2
        state = select_blocks(original.state_dict(), selected)
        for key, value in student.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)
        fitted, details = shorten(
            checkpoint, native, [3, 2, 1, 0], 2, 2, 128, 2, 716, torch.device("cpu"), gain_steps=12
        )
        adjusted, adjusted_info = shorten(
            checkpoint,
            native,
            [3, 2, 1, 0],
            2,
            2,
            128,
            2,
            716,
            torch.device("cpu"),
            gain_steps=12,
            readout_fit="combined",
        )
        assert adjusted.native_skip and adjusted.rgb[0].in_channels == 48
        assert adjusted.rgb.condition.weight[:, 32:].abs().max() > 0
        ready = Path(work) / "adjusted.safetensors"
        write(adjusted, ready, adjusted_info)
        assert restore(ready).native_skip
        pruning = details["fit"]["pruning"]
        assert pruning["indices"] == selected
        assert pruning["adjusted_fit"] < pruning["records"][-1]["fit"]
        for key, value in apply_gains(state, pruning["gains"]).items():
            torch.testing.assert_close(value, fitted.state_dict()[key], rtol=0, atol=0)
        for invalid in ([], [[1, 1]], [[1, 1], [0, 0]], [[float("nan"), 1], [1, 1]]):
            try:
                apply_gains(state, invalid)
            except ValueError:
                continue
            raise AssertionError(invalid)
        student.requires_grad_(False).eval()
        fitted.requires_grad_(False).eval()
        frames = torch.from_numpy(np.load(native))
        random = torch.Generator().manual_seed(117)
        examples = [sample(fitted, frames, 128, random)]
        error = distance(student, examples)
        refit = fit_gains(student, examples, 24)
        assert distance(student, examples) == error
        student.load_state_dict(apply_gains(state, refit))
        assert distance(student, examples) < error
        student.load_state_dict(state)
        reduced = Path(work) / "reduced.safetensors"
        write(student, reduced, spec)
        plan = make_plan(
            argparse.Namespace(
                initial=reduced,
                name="test",
                manifest=checkpoint,
                maximum_pixels=256**2,
                seconds=120,
                warmup=24,
                phase=1,
                distribution=0.2,
                rate=1e-5,
                seed=1713,
                native_skip=True,
            )
        )
        variant = plan.build()
        assert variant.native_skip and variant.rgb[0].in_channels == 48
        for key in ("rgb.0.weight", "rgb.condition.weight"):
            weights = variant.state_dict()[key]
            assert not weights[:, 32:].count_nonzero()
        for bad in ([0, 1, 3], [0, 2], [0, 5], [1, 2], [0, 1, 0, 1]):
            try:
                select_blocks(original.state_dict(), bad)
            except ValueError:
                continue
            raise AssertionError(bad)
        reloaded = restore(reduced)
        assert len(reloaded.predictor.blocks) == 2
        print("Portable check passed", selected, flush=True)


def verify(number: int) -> None:
    """Check the two real input strides against exact unpruned FP32 starts and one pruned variant."""
    parent = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    options = dict(parent.options, basis="transport", margin=64)
    skip = replace(
        parent,
        architecture="transport_v8",
        options=options,
        initial=number,
        number=number + 9000,
        network=dict(parent.network, native_skip=True),
    )
    model = skip.build().to(memory_format=torch.channels_last)
    stride = SPACES[parent.source].stride
    means = inputs(parent)[:1, :, : 192 // stride, : 320 // stride].contiguous(
        memory_format=torch.channels_last
    )
    noise = torch.randn(1, 32, 24, 40)
    control = parent.build(initialize=False).to(memory_format=torch.channels_last)
    from safetensors.torch import load_file

    control.load_state_dict(load_file(parent.output() / "checkpoints" / "model.safetensors"))
    with torch.no_grad():
        baseline = control.decode(means, noise=noise)
        torch.testing.assert_close(model.decode(means, noise=noise), baseline, atol=2e-5, rtol=2e-5)
    selected = [0, 1, 4, 5, 8, 9, 14, 15]
    reduced = replace(
        skip,
        network=dict(skip.network, depth=len(selected)),
        options=dict(options, keep_blocks=selected),
    )
    shorter = reduced.build().to(memory_format=torch.channels_last)
    control.predictor.blocks = nn.ModuleList(control.predictor.blocks[i] for i in selected)
    with torch.no_grad():
        torch.testing.assert_close(
            shorter.decode(means, noise=noise),
            control.decode(means, noise=noise),
            atol=2e-5,
            rtol=2e-5,
        )
    local = means[:, :, 64 // stride :, 64 // stride : 192 // stride].contiguous(
        memory_format=torch.channels_last
    )
    pixels = shorter.decode_crop(local, means, torch.tensor([[64, 64]]))
    pixels.float().abs().mean().backward()
    assert pixels.shape == (1, 3, 128, 128)
    for name, parameter in shorter.named_parameters():
        if parameter.requires_grad and (
            parameter.grad is None or not parameter.grad.isfinite().all()
        ):
            raise ValueError(name)
    for layer in (shorter.rgb[0], shorter.rgb.condition):
        assert layer.weight.grad[:, 32:].abs().max().item() > 0
    shorter.eval().requires_grad_(False)
    with torch.inference_mode():
        for layer in (shorter.rgb[0], shorter.rgb.condition):
            layer.weight[:, 32:].normal_(std=0.01)
        result = shorter.decode(means, noise=noise)
        for other in (
            shorter.decode(means, core=128, noise=noise),
            decode_streamed(shorter, means, 128, "cpu", noise),
        ):
            torch.testing.assert_close(result, other, atol=4e-5, rtol=3e-5)
    print("Ready", number, len(selected), "of", len(model.predictor.blocks), "blocks", flush=True)


if __name__ == "__main__":
    torch.manual_seed(1729)
    torch.set_num_threads(8)
    portable()
    for value in sys.argv[1:]:
        verify(int(value))
