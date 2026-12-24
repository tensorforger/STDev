"""Test compact initialization, equivalence after depth growth and tile margins on CPU."""

import sys

import torch
from safetensors.torch import load_file

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from conditioned_v1 import teacher
from interface import Plan
from swift_v1 import Swift, decode, import_preview, preview, preview_input


def check(source: str, ancestor: int) -> None:
    reader = preview()
    _, alpha = teacher()
    stats = load_file(
        ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment" / f"{source}_512.safetensors"
    )
    inputs = 24 if source == "h3" else 32
    stride = 16 if source == "h3" else 8
    codes = torch.randn(1, inputs, 720 // stride, 896 // stride)
    model = Swift(source, kernel=5, depth=2)
    import_preview(model, stats)
    model.eval()
    direct = preview_input(codes, reader, stats, alpha)
    folded = model.stem(codes)
    diff = (direct - folded).abs()
    interior = diff[:, :, 1:-1, 1:-1]
    print(
        source,
        "interior fold error",
        float(interior.max()),
        "global",
        float(diff.max()),
        flush=True,
    )
    torch.testing.assert_close(
        direct[:, :, 1:-1, 1:-1], folded[:, :, 1:-1, 1:-1], rtol=1e-4, atol=5e-5
    )
    actual = model(codes)
    expected = torch.nn.Sequential(*list(reader.children())[1:])(direct)[:, :3]
    torch.testing.assert_close(
        expected[:, :, 32:-32, 32:-32], actual[:, :, 32:-32, 32:-32], rtol=2e-4, atol=2e-4
    )
    original = load_run(PHASE / "runs" / f"run_{ancestor:04d}.py").plan
    parent = original.build(initialize=False)
    parent.load_state_dict(
        load_file(original.output() / "checkpoints" / "model.safetensors"), strict=True
    )
    trial = Plan(
        9975,
        source,
        "compact check",
        architecture="swift_v1",
        initial=ancestor,
        network=dict(native_depth=2, depth=3, mid_depth=1, fine_depth=1, kernel=5),
    )
    grown = trial.build()
    y = parent(codes)
    z = grown(codes)
    print(source, "grown deviation", float((y - z).abs().max()), flush=True)
    torch.testing.assert_close(y, z, rtol=5e-5, atol=5e-5)
    grown.native[-2].weight.normal_(0, 0.01)
    for branch in (grown.coarse, grown.detail, grown.native[2], grown.fine_blocks):
        for block in branch:
            block.branch[-1].weight.normal_(0, 0.01)
    for model in (grown, Swift(source, width=64, middle=32, depth=2, native_depth=2, direct=True)):
        tiled = decode(model, codes, core=256)
        full = decode(model, codes)
        print(source, "tiled", model.direct, float((full - tiled).abs().max()), flush=True)
        torch.testing.assert_close(full, tiled, rtol=2e-5, atol=2e-5)


@torch.inference_mode()
def main() -> None:
    torch.manual_seed(12111)
    torch.set_num_threads(6)
    check("h3", 18)
    check("flux", 19)


if __name__ == "__main__":
    main()
