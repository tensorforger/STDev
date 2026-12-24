"""Window attention at the physical image boundary."""

import torch
from torch import Tensor
from torch.nn import functional

from stdev.pipelines.flux2.model import TransformerBlock, window_merge, window_partition


def partial_attention(block: TransformerBlock, tokens: Tensor) -> Tensor:
    """Aggregate only valid keys at the image boundary.

    args:
        block: shifted or ordinary 8 × 8 attention with per-head relative biases
        tokens: [B,H,W,D] normalized and modulated features, with no padding
    returns:
        output: [B,H,W,D] attended features in input order and dtype
    """
    batch, height, width, channels = tokens.shape
    shift = block.shift
    padding = (0, 0, shift, (-width - shift) % 8, shift, (-height - shift) % 8)
    values = functional.pad(block.qkv(tokens), padding)
    valid = functional.pad(
        torch.ones((1, height, width, 1), device=tokens.device, dtype=torch.bool), padding
    )
    keys = window_partition(valid).squeeze(-1)
    windows = window_partition(values)
    count = windows.shape[1]
    q, k, v = (
        windows.reshape(batch * count, 64, 3, block.heads, block.head_dim)
        .permute(2, 0, 3, 1, 4)
        .unbind()
    )
    bias = block.relative_bias[:, block.relative_index].to(v.dtype)
    mask = bias[None].masked_fill(~keys[0, :, None, None, :], float("-inf"))
    attended = functional.scaled_dot_product_attention(
        block.query_norm(q),
        block.key_norm(k),
        v,
        attn_mask=mask.repeat(batch, 1, 1, 1) if batch > 1 else mask,
    )
    output = window_merge(
        attended.transpose(1, 2).reshape(batch, count, 64, channels),
        values.shape[1],
        values.shape[2],
    )
    return block.attention_output(
        output[:, shift : shift + height, shift : shift + width].contiguous()
    )


def run_block(block: torch.nn.Module, tokens: Tensor, condition: Tensor | None) -> Tensor:
    """Run one predictor block with convolution confined to the original image.

    args:
        block: trainable or inference-specialized transformer block
        tokens: [B,H,W,D] at stride eight, without any replicated keys
        condition: [B,K] time conditioning, or None for the fixed one-call predictor
    returns:
        result: [B,H,W,D] after both residuals
    """
    if (tokens.shape[1] % 8 == 0 and tokens.shape[2] % 8 == 0) or getattr(
        block, "attention", False
    ):
        return block(tokens) if condition is None else block(tokens, condition)
    model = getattr(block, "model", block)
    if condition is None:
        tokens = tokens + partial_attention(model, model.first(tokens))
        return tokens + model._feed_forward(model.second(tokens))
    a, b, c, d, e, f = model.modulation(condition)[:, None, None, :].chunk(6, dim=-1)
    tokens = tokens + c * partial_attention(model, model.norm(tokens) * (1 + b) + a)
    return tokens + f * model._feed_forward(model.norm(tokens) * (1 + e) + d)
