"""Check direct readout transfer beyond the two trained native layouts."""

import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.direct import SPACES, LatentSpace

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
from initialize import OUTPUT, calibrate, configuration, initialize, restore, write
from interface import Plan


def synthetic(space: LatentSpace) -> None:
    """Recover known geometry, reload trainable weights and check the full-frame and tiled paths."""
    factor = space.stride // 8
    data = torch.randn(32, space.channels, 18, 24)
    kernel = torch.randn(32 * factor**2, space.channels, 3, 3) * 0.04
    targets = functional.pixel_shuffle(functional.conv2d(data, kernel, padding=1), factor)
    stats, fit = calibrate(data.numpy(), targets.numpy(), 24, 8, torch.device("cpu"))
    assert fit["raw_ay_rmse"] < 1e-4 and fit["stride"] == space.stride
    assert fit["channels"] == space.channels
    for effort in ("low", "medium"):
        model = initialize(space, effort, stats)
        description = dict(
            space=asdict(space), effort=effort, network=configuration(effort), fit=fit
        )
        OUTPUT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT) as temp:
            path = Path(temp) / "test.safetensors"
            write(model, path, description)
            loaded = restore(path)
        sample = data[:2]
        with torch.no_grad():
            full = model.decode(sample)
            tiled = loaded.decode(sample, core=128)
            err = (tiled - full).abs().max()
            assert full.shape == (len(sample), 3, 18 * space.stride, 24 * space.stride)
            torch.testing.assert_close(full, tiled, rtol=0.0001, atol=0.0001)
        signed = loaded(sample)
        torch.testing.assert_close(signed * 0.5 + 0.5, full)
        cropped = sample[:, :, 2:14, 2:18]
        torch.testing.assert_close(
            loaded(cropped, sample), loaded.local(cropped, loaded.context(sample))
        )
        signed.abs().mean().backward()
        for parameter in loaded.parameters():
            assert (
                parameter.requires_grad
                and parameter.grad is not None
                and parameter.grad.isfinite().all()
            )
        print(
            space.name,
            effort,
            "alignment RMSE",
            fit["raw_ay_rmse"],
            "tiling max",
            err.item(),
            flush=True,
        )


@torch.no_grad()
def compare(space: LatentSpace) -> None:
    """Compare a new initialization against the actual paired calibration on the current machine."""
    maps = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment"
    stats = load_file(maps / f"{space.name}_512.safetensors")
    for effort, compact in (("low", False), ("low", True), ("medium", False)):
        model = initialize(space, effort, stats, compact)
        if effort == "low":
            number = (60 if compact else 50) + int(space.name == "flux")
            original = load_run(RESEARCH_DIRECTORY / "ar12_taiga" / "runs" / f"run_{number:04d}.py")
            baseline = original.plan.build()
        else:
            baseline = Plan(
                9999,
                space.name,
                "calibration",
                architecture="field_v1",
                options=dict(calibration=512),
            ).build()
        inputs = torch.randn(2, space.channels, 16, 24)
        expected = baseline.local(inputs, baseline.context(inputs))
        actual = model.local(inputs, model.context(inputs))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        print(
            space.name,
            effort,
            "compact" if compact else "base",
            "identical transferred output",
            flush=True,
        )


def main() -> None:
    torch.manual_seed(30514)
    torch.set_num_threads(6)
    for channels, stride in ((4, 8), (16, 8), (32, 16), (24, 8)):
        synthetic(LatentSpace(f"synthetic_{channels}_{stride}", channels, stride))
    if "--trained-layouts" in sys.argv:
        for space in SPACES.values():
            compare(space)


if __name__ == "__main__":
    main()
