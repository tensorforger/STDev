"""Verify calibrated initialization and transfer into a larger direct model on training codes."""

import json
import sys

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from field_v1 import initialize_readout
from interface import Plan
from photos import TAIGA


def validate(source: str, parent: int) -> None:
    """Warm-start the field branch at zero, then check exact region selection after a weight change."""
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "packages" / f"run_{parent:04d}"
    original = TaigaDecoder(next(root.glob("*.safetensors")), device="cpu", dtype=torch.float32)
    plan = Plan(
        9876,
        source,
        "test",
        initial=parent,
        architecture="field_v1",
        network=dict(field_width=320),
        options=dict(field_init="1step"),
    )
    model = plan.build().bfloat16().float().eval().to(memory_format=torch.channels_last)
    stride = model.stride
    shard, row = json.loads((TAIGA / "index.json").read_text())[13]
    code = torch.tensor(
        np.load(TAIGA / f"{source}_{shard:03d}.npy", mmap_mode="r")[row], dtype=torch.float32
    )
    code = code[None, :, : 528 // stride, : 704 // stride].contiguous(
        memory_format=torch.channels_last
    )
    expected = original(code)
    before = model.decode(code)
    torch.testing.assert_close(before, expected, rtol=0, atol=0)
    model.field.output.weight.normal_(0, 0.005)
    full = model.decode(code)
    tiled = model.decode(code, core=256, destination="cpu")
    difference = float((full - tiled).abs().max())
    torch.testing.assert_close(full, tiled, rtol=5e-5, atol=5e-5)
    assert (before - full).abs().max() > 0.001
    training = model.decode_crop(code, code, torch.tensor([[0, 0]])) * 0.5 + 0.5
    torch.testing.assert_close(full, training, rtol=5e-5, atol=5e-5)
    calibrated = plan.build(initialize=False).eval().to(memory_format=torch.channels_last)
    initialize_readout(calibrated, 512)
    assert torch.isfinite(calibrated.decode(code[:, :, :8, :8])).all()
    print(
        source,
        "initial error",
        float((before - expected).abs().max()),
        "trained field max",
        difference,
        flush=True,
    )


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(10)
    torch.manual_seed(7930)
    for source, parent in (("h3", 28), ("flux", 29)):
        validate(source, parent)


if __name__ == "__main__":
    main()
