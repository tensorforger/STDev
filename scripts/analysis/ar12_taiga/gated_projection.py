"""Join each gated transformer skip with the next branch's normalization."""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from stdev.pipelines.taiga.fused_flow import DTYPE, InferenceBlock, modulate


@triton.jit
def residual_norm(
    source: tl.tensor,
    update: tl.tensor,
    gate: tl.tensor,
    modulation: tl.tensor,
    combined: tl.tensor,
    activated: tl.tensor,
    positions: tl.constexpr,
    channels: tl.constexpr,
    part: tl.constexpr,
    dtype: tl.constexpr,
    block: tl.constexpr,
    rows: tl.constexpr,
) -> None:
    """Round both the gated update and the residual sum before the next normalization."""
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    c = tl.arange(0, block)
    valid = c < channels
    indexes = row[:, None] * channels + c[None, :]
    start = (row[:, None] // positions * 6) * channels + c[None, :]
    offset = start + part * channels
    gate_offset = start + (5 - part) * channels
    weight = tl.load(gate + gate_offset, mask=valid[None, :], other=0).to(tl.float32)
    value = tl.load(update + indexes, mask=valid[None, :], other=0).to(tl.float32)
    current = tl.load(source + indexes, mask=valid[None, :], other=0).to(tl.float32)
    if dtype == tl.bfloat16:
        change = tl.inline_asm_elementwise(
            "mul.rn.bf16x2 $0, $1, $2;",
            constraints="=r,r,r",
            args=[weight.to(dtype), value.to(dtype)],
            dtype=tl.bfloat16,
            is_pure=True,
            pack=2,
        ).to(tl.float32)
    else:
        change = (weight * value).to(dtype).to(tl.float32)
    values = (current + change).to(dtype).to(tl.float32)
    tl.store(combined + indexes, values, mask=valid[None, :])
    mean = tl.sum(values, axis=1) / channels
    centered = tl.where(valid[None, :], values - mean[:, None], 0.0)
    variance = tl.sum(centered * centered, axis=1) / channels
    normalized = (centered * tl.rsqrt(variance[:, None] + 1e-6)).to(dtype).to(tl.float32)
    a = tl.load(modulation + offset, mask=valid[None, :], other=0).to(tl.float32)
    b = tl.load(modulation + offset + channels, mask=valid[None, :], other=0).to(tl.float32)
    gain = (1.0 + b).to(dtype).to(tl.float32)
    result = (normalized * gain).to(dtype).to(tl.float32) + a
    tl.store(activated + indexes, result, mask=valid[None, :])


def combine(
    source: Tensor,
    update: Tensor,
    gate: Tensor,
    modulation: Tensor,
    part: int,
    rows: int = 4,
    warps: int = 4,
) -> tuple[Tensor, Tensor]:
    """Return [B,H,W,C] tokens and the next branch's input from two matching maps and [B,6C] gates."""
    n, h, w, c = source.shape
    if (
        h * w % rows
        or min(source.shape) < 1
        or update.shape != source.shape
        or source.numel() >= 2**31
        or n * 6 * c >= 2**31
        or modulation.shape != (n, 6 * c)
        or gate.shape != modulation.shape
        or part not in (0, 3)
        or any(
            t.dtype != source.dtype or t.device != source.device or not t.is_contiguous()
            for t in (source, update, gate, modulation)
        )
    ):
        raise ValueError("Expected matching tokens and modulation")
    combined = torch.empty_like(source)
    activated = torch.empty_like(source)
    residual_norm[(n * h * w // rows,)](
        source,
        update,
        gate,
        modulation,
        combined,
        activated,
        h * w,
        c,
        part,
        DTYPE[source.dtype],
        triton.next_power_of_2(c),
        rows,
        num_warps=warps,
    )
    return combined, activated


class Chain(nn.Module):
    """Evaluate a fixed sequence of iterative predictor blocks as one group."""

    def __init__(self, layers: nn.ModuleList, rows: int = 4, warps: int = 4) -> None:
        super().__init__()
        self.layers = layers
        self.rows = rows
        self.warps = warps
        if not layers or any(
            not isinstance(block, InferenceBlock) or block.fixed or not block.adaptive
            for block in layers
        ):
            raise ValueError("Expected iterative predictor blocks")

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        """[B,H,W,C] tokens and [B,K] time features to transformed [B,H,W,C] tokens."""
        modulation = self.layers[0].model.modulation(condition)
        activated = modulate(x, modulation, 0)
        for index, layer in enumerate(self.layers):
            branch = layer.attend(activated)
            x, activated = combine(x, branch, modulation, modulation, 3, self.rows, self.warps)
            update = layer.feed_forward(activated)
            if index + 1 < len(self.layers):
                next_modulation = self.layers[index + 1].model.modulation(condition)
                x, activated = combine(
                    x, update, modulation, next_modulation, 0, self.rows, self.warps
                )
                modulation = next_modulation
            else:
                x = x + modulation[:, None, None, :].chunk(6, dim=-1)[5] * update
        return x
