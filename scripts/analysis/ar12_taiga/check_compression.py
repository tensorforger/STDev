"""Check portable Low shortening against AR12's independently fitted training projections."""

import json
import sys
from dataclasses import asdict

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.benchmark.run_files import load_run
from stdev.paths import REPOSITORY_ROOT
from stdev.pipelines.taiga.direct import SPACES

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
from compress import compress
from fit_compact import DEFAULTS, FOLDER, PHASE, TAIGA
from initialize import construct


def check(number: int, comparison: str, **options: int | bool) -> None:
    """Reproduce a reference calibration and verify gradients and center-tile agreement."""
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    info = dict(
        space=asdict(SPACES[plan.source]), effort="low", network=DEFAULTS | plan.network, fit={}
    )
    teacher = construct(info)
    teacher.load_state_dict(load_file(plan.output() / "checkpoints" / "model.safetensors"))
    entries = json.loads((TAIGA / "index.json").read_text())[:576]
    if entries != [[0, index] for index in range(576)]:
        raise ValueError("Expected a contiguous slice of screened training codes")
    means = np.load(TAIGA / f"{plan.source}_000.npy", mmap_mode="r")
    student, updated = compress(teacher, info, means, **options)
    stats = updated["fit"]["projection"]
    metrics = json.loads((FOLDER / f"{comparison}.json").read_text())
    target = metrics.get("after", metrics.get("distillation_rms"))
    assert abs(stats["rms_levels"] - target) < 0.0001, (target, stats)
    expected = load_file(FOLDER / f"{comparison}.safetensors")
    layer = student.get_submodule(stats["layer"])
    channels = expected["weight"].shape[1]
    torch.testing.assert_close(layer.weight[:, :channels], expected["weight"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(layer.bias, expected["bias"], atol=1e-5, rtol=1e-5)
    assert not layer.weight[:, channels:].count_nonzero()
    sample = torch.from_numpy(means[512:514, :, :24, :32].copy()).float()
    result = student(sample)
    result.abs().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in student.parameters())
    with torch.no_grad():
        tiled = student.decode(sample, core=128)
        full = result * 0.5 + 0.5
        torch.testing.assert_close(tiled, full, rtol=1e-4, atol=1e-4)
    print(
        number,
        options,
        round(stats["rms_levels"], 5),
        "RGB levels, max tile error",
        (tiled - full).abs().max().item(),
        flush=True,
    )


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(82241)
    check(60, "preview_0060_512", scale=4)
    check(60, "preview_0060_512", scale=4, middle=96)
    check(61, "preview_0061_512", scale=4)
    check(47, "packed_0047_512", scale=8)
    check(65, "compact_0065_512_0_1", depth=0, skip=True)
    check(67, "compact_0067_512_0_1", depth=0, skip=True)
    check(67, "compact_0067_512_0_0", depth=0)


if __name__ == "__main__":
    main()
