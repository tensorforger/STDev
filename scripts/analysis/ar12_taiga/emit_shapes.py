"""Compile candidate kernels without CUDA allocation, rejecting workgroups over 96 KiB."""

from collections.abc import Iterator

import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

from stdev.pipelines.taiga.fused_rgb import Configuration, emit


def shapes(scale: int) -> Iterator[Configuration]:
    variants = {
        2: [
            (64, 16, 32, 2, 1),
            (128, 16, 32, 3, 2),
            (128, 16, 32, 4, 2),
            (256, 16, 32, 3, 4),
            (128, 16, 16, 4, 2),
            (64, 16, 16, 3, 1),
        ],
        4: [
            (64, 64, 32, 3, 2),
            (64, 64, 64, 3, 4),
            (128, 64, 32, 3, 4),
            (128, 64, 64, 3, 4),
            (128, 32, 64, 3, 4),
            (64, 32, 32, 3, 2),
        ],
        8: [
            (64, 64, 32, 3, 2),
            (64, 64, 64, 3, 4),
            (128, 64, 32, 3, 4),
            (128, 64, 64, 3, 4),
            (64, 128, 32, 3, 4),
            (64, 128, 64, 3, 4),
            (128, 64, 32, 4, 4),
            (128, 64, 64, 4, 4),
        ],
    }
    for m, n, k, s, w in variants[scale]:
        for contiguous in (False, True):
            yield Configuration(m, n, k, s, w, contiguous)


def narrowed(channels: int) -> Iterator[Configuration]:
    """Kernel options for the 4× RGB layer when its input has 16 to 64 channels."""
    if channels not in (16, 32, 64):
        raise ValueError(channels)
    yield Configuration(64, 64, 64, 3, 4, False)
    for width in sorted({min(32, channels), channels}):
        for rows, columns, stages, warps in [
            (64, 64, 3, 2),
            (64, 64, 3, 4),
            (128, 64, 3, 4),
            (128, 64, 4, 4),
            (128, 16, 3, 2),
            (128, 16, 4, 2),
            (256, 16, 3, 4),
            (128, 32, 3, 2),
            (64, 32, 3, 1),
            (64, 16, 3, 1),
        ]:
            yield Configuration(rows, columns, width, stages, warps, False)


def middle(channels: int) -> Iterator[Configuration]:
    """Kernel options for the previous 2× SiLU layer with 128 input channels."""
    for width in (32, 64):
        for rows, columns, stages, warps in [
            (64, 64, 3, 2),
            (64, 64, 3, 4),
            (128, 64, 3, 4),
            (128, 64, 4, 4),
            (64, 128, 3, 4),
            (128, 128, 2, 4),
        ]:
            if columns <= 4 * channels:
                yield Configuration(rows, columns, width, stages, warps, False)


def check(scale: int, channels: int, config: Configuration, destinations: int = 3) -> None:
    side = 1024 // scale if destinations == 3 else 128
    names = emit.arg_names
    sig = {name: "*bf16" if name in names[:3] else "constexpr" for name in names}
    sig["output"] = "*fp32" if destinations == 3 else "*bf16"
    spec = (
        side,
        side,
        channels,
        scale,
        config.m,
        config.n,
        config.k,
        config.stages,
        tl.bfloat16,
        config.contiguous,
        destinations,
    )
    args = ASTSource(
        emit,
        signature=sig,
        constexprs=dict(zip(names[4:], spec, strict=True)),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},
    )
    compiled = compile(args, target=GPUTarget("cuda", 120, 32), options={"num_warps": config.warps})
    print(
        scale,
        channels,
        config,
        compiled.metadata.shared,
        len(compiled.asm["cubin"]),
        compiled.asm["ptx"].count("mma.sync"),
        flush=True,
    )
    if compiled.metadata.shared > 96 * 1024:
        raise ValueError("Large workgroup")


if __name__ == "__main__":
    for scale, channels in [(8, 128), (4, 64), (2, 32), (4, 96)]:
        for shape in shapes(scale):
            check(scale, channels, shape)
    for channels in (16, 32, 64):
        for shape in narrowed(channels):
            check(4, channels, shape)
        for shape in middle(channels):
            check(2, 128, shape, channels)
