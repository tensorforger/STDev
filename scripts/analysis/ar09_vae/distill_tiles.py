"""Trace and test aligned decoder tiles, including the direct code and full-resolution branches."""

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from distill_curve import load
from distill_eval import BASE, EXPERIMENT, ROOT, codes, verify
from frozen_curve import payload
from frozen_locality import dependency
from local_support import Span, decoder_span, pyramid_support
from response_controls import write_json

CORE = Span(48, 80)
INDICES = [350, 841]


def down(span: Span, scale: int) -> Span:
    """Trace nearest-neighbor repetition back to the source interval."""
    return Span(span.start // scale, (span.stop + scale - 1) // scale)


def union(left: Span, right: Span) -> Span:
    return Span(min(left.start, right.start), max(left.stop, right.stop))


def support(model: nn.Module) -> tuple[int, int]:
    """Return required symmetric context and the alignment grid, in latent sites."""
    decoder = model.decoder
    target = CORE.pixels()
    if type(model).__name__ == "LocalKVAE":
        needed = decoder_span(target, model)
        grid = decoder.mid.attn_1.window
    elif isinstance(decoder, nn.Sequential) and isinstance(decoder[1], nn.SiLU):
        needed = pyramid_support(target, decoder)
        grid = 1
    else:
        assert isinstance(decoder, nn.Sequential) and isinstance(decoder[1], nn.Sequential)
        assert [layer.shift for layer in decoder[1]] == [
            4 * (i % 2) for i in range(len(decoder[1]))
        ]
        assert set(decoder._modules) - {str(i) for i in range(10)} <= {"condition", "refine"}
        grid = 8
        fine = pyramid_support(pyramid_support(target, decoder[9]), decoder[8])
        if hasattr(decoder, "refine"):
            fine = union(fine, pyramid_support(target, decoder.refine))
        fine = pyramid_support(fine, decoder[7])
        middle = pyramid_support(pyramid_support(fine, decoder[6]), decoder[5])
        middle = pyramid_support(middle, decoder[4])
        needed = middle
        for index in reversed(range(4)):
            needed = pyramid_support(needed, decoder[index])
        if hasattr(decoder, "condition"):
            assert decoder.condition.kernel_size == (1, 1)
            raw = union(down(fine, 4), down(middle, 2)).required(decoder.condition)
            assert union(raw, needed) == needed
        if not hasattr(decoder, "refine"):
            assert CORE.start - needed.start == dependency(len(decoder[1]))
    aligned = needed.partition(grid)
    halo = max(CORE.start - aligned.start, aligned.stop - CORE.stop)
    assert 0 < halo < 40 and halo % grid == CORE.start % grid == CORE.stop % grid == 0
    return halo, grid


@torch.inference_mode()
def measure(name: str, source: torch.Tensor) -> dict:
    """Check FP32 [N,32,128,128] Steppe latents against CPU decoding on full and cropped grids."""
    model = load(name, "model")
    halo, grid = support(model)
    margins = sorted({0, min(8, halo), halo, halo + 4})
    values = []

    def render(raw: torch.Tensor) -> torch.Tensor:
        """Floating CPU [1,32,h,w] codes to unclipped FP32 [1,3,8h,8w] on the unit scale."""
        codes = raw.contiguous(memory_format=torch.channels_last)
        return model.reconstruct(codes).float().add(1).mul(0.5)

    for example in source.split(1):
        center = slice(CORE.pixels().start, CORE.pixels().stop)
        core = render(example)[..., center, center]
        assert core.shape == (1, 3, 256, 256) and torch.isfinite(core).all()
        history = {}
        for margin in margins:
            region = slice(CORE.start - margin, CORE.stop + margin)
            patch = example[..., region, region]
            offset = slice(8 * margin, 8 * margin + 256)
            small = render(patch)[..., offset, offset]
            diff = (small - core).abs()
            item = dict(
                max_error=diff.max().item(), rms_bytes=255 * diff.square().mean().sqrt().item()
            )
            if margin == halo:
                changed = torch.zeros_like(example)
                changed[..., region, region] = patch
                fixed = render(changed)[..., center, center]
                torch.testing.assert_close(fixed, core, atol=0, rtol=0)
                assert item["max_error"] < 1e-4
                item["fixed_shape_max"] = (fixed - core).abs().max().item()
            history[str(margin)] = item
        values.append(history)
    return dict(
        name=name,
        weights=verify(name),
        indices=INDICES,
        inputs=payload(source),
        halo=halo,
        grid=grid,
        by_image=values,
        metrics=[
            dict(
                margin=m,
                aligned=m % grid == 0,
                max_error=max(v[str(m)]["max_error"] for v in values),
                rms_bytes=(sum(v[str(m)]["rms_bytes"] ** 2 for v in values) / len(values)) ** 0.5,
            )
            for m in margins
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.trace:
        for name in args.names:
            print(name, support(load(name, "model")), flush=True)
        return
    assert BASE == "0133"
    source = codes(EXPERIMENT)[INDICES]
    for name in args.names:
        row = measure(name, source)
        write_json(ROOT / "tiles" / (name + ".json"), row)
        print(
            name,
            row["halo"],
            row["grid"],
            [(v["margin"], round(v["rms_bytes"], 6)) for v in row["metrics"]],
            flush=True,
        )


if __name__ == "__main__":
    main()
