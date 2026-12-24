"""Test the merged RGB initialization independently of native encoder or training behavior."""

import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.ayvae.translator import align

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from conditioned_v1 import Conditioned, alignment, decode, teacher


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(42)
    readout, opacity = teacher()
    for source in ("h3", "flux"):
        inputs = 24 if source == "h3" else 32
        model = Conditioned(source)
        model.initialize_ay()
        model.eval().to(memory_format=torch.channels_last)
        stats = alignment(source)
        stride = model.stride
        codes = torch.randn((1, inputs, 256 // stride, 320 // stride))
        raw = align(codes, stats) * stats["scale"] + stats["center"]
        control = torch.cat((raw, opacity.view(1, -1, 1, 1).expand(1, -1, *raw.shape[-2:])), 1)
        projected = torch.cat((readout[0](control), readout.condition(control)), 1)
        stem = model.stem(codes)
        torch.testing.assert_close(stem, projected, atol=1e-4, rtol=1e-4)
        reference = readout(control)[:, :3]
        actual = model(codes)
        torch.testing.assert_close(reference, actual, atol=0.002, rtol=1e-4)
        print(
            source,
            "stem",
            float((stem - projected).abs().max()),
            "output",
            float((actual - reference).abs().max()),
            flush=True,
        )
        del model
        model = (
            Conditioned(source, width=64, depth=2, middle=32, fine=16, context=32)
            .eval()
            .to(memory_format=torch.channels_last)
        )
        codes = torch.randn((1, inputs, 704 // stride, 848 // stride))
        full = decode(model, codes)
        tiled = decode(model, codes, 192)
        torch.testing.assert_close(full, tiled, atol=2e-5, rtol=0)
        print(source, "tile", float((full - tiled).abs().max()), flush=True)


if __name__ == "__main__":
    main()
