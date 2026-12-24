"""Compare real-edge attention against independent rectangular-window and tiled references."""

import argparse

import torch
from torch import Tensor
from torch.nn import functional

from stdev.pipelines.flux2.model import ModelConfig, TransformerBlock
from stdev.pipelines.taiga.partial import partial_attention
from stdev.vaes.taiga import TaigaDecoder


def explicit(block: TransformerBlock, x: Tensor) -> Tensor:
    """Compute attention in cropped windows on normalized [B,H,W,D] tokens of any size."""
    batch, h, w, d = x.shape
    out = torch.empty_like(x)
    for top in range(-block.shift, h, 8):
        for left in range(-block.shift, w, 8):
            y, xpos = max(0, top), max(0, left)
            rows, cols = min(h, top + 8) - y, min(w, left + 8) - xpos
            positions = (
                torch.arange(64, device=x.device)
                .reshape(8, 8)[y - top : y - top + rows, xpos - left : xpos - left + cols]
                .flatten()
            )
            patch = x[:, y : y + rows, xpos : xpos + cols]
            q, k, v = (
                block.qkv(patch)
                .reshape(batch, rows * cols, 3, block.heads, block.head_dim)
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            ids = block.relative_index[positions[:, None], positions[None, :]]
            bias = block.relative_bias[:, ids]
            attention = functional.scaled_dot_product_attention(
                block.query_norm(q), block.key_norm(k), v, attn_mask=bias
            )
            out[:, y : y + rows, xpos : xpos + cols] = attention.transpose(1, 2).reshape(
                batch, rows, cols, d
            )
    return block.attention_output(out)


def windows(device: str) -> None:
    """Cover both shifts, batches, narrow last windows and frames smaller than a window."""
    torch.manual_seed(451)
    for shift in (False, True):
        m = (
            TransformerBlock(ModelConfig(width=128, mlp_hidden=256, head_dim=64), shift)
            .eval()
            .to(device)
        )
        m.relative_bias.normal_(std=0.4)
        optimized = None
        if device == "cuda":
            from stdev.pipelines.taiga.fused_flow import InferenceBlock

            optimized = InferenceBlock(m, depthwise=True)
        for h, w in (
            (2, 2),
            (8, 8),
            (8, 10),
            (14, 8),
            (12, 12),
            (18, 22),
            (32, 16),
            (34, 46),
            (14, 26),
        ):
            x = torch.randn(2, h, w, 128, device=device)
            correct = explicit(m, x)
            revised = partial_attention(m, x)
            torch.testing.assert_close(revised, correct, atol=2e-5, rtol=2e-5)
            if h % 8 == w % 8 == 0:
                torch.testing.assert_close(revised, m._attention(x), atol=2e-5, rtol=2e-5)
            if optimized:
                torch.testing.assert_close(optimized.attend(x), correct, atol=3e-5, rtol=3e-5)
                torch.testing.assert_close(
                    optimized.feed_forward(x), m._feed_forward(x), atol=3e-5, rtol=3e-5
                )
        print("Windows", device, shift, flush=True)


def decoders(source: str) -> None:
    """Compare a partial frame across eager, graph, tiled tokens and host state."""
    torch.manual_seed(984)
    for effort in ("high", "medium"):
        eager = TaigaDecoder.from_effort(source, effort, mask_partial=True)
        model = eager.accelerated()
        for h, w in ((208, 304), (272, 240), (320, 320)):
            z = (
                torch.randn(1, eager.channels, h // model.stride, w // model.stride, device="cuda")
                * 0.8
            )
            shape = (1, 32, h // 8, w // 8)
            noise = torch.randn(shape, device="cuda") * model.model.noise
            reference = eager.decode(z, noise=noise)
            fast = model.decode(z, noise=noise)
            graph = model.capture(z, optimized=True)
            generated = graph(z, seed=917)
            torch.testing.assert_close(generated, model.decode(z, seed=917), atol=1e-5, rtol=1e-5)
            del graph
            tests = {
                "eager": reference,
                "tile": model.decode(z, noise=noise, core=128),
                "host": model.decode(
                    z.cpu(),
                    noise=noise.cpu(),
                    core=128,
                    offload_state=True,
                    token_group=2,
                    pin_tokens=True,
                ),
            }
            for label, other in tests.items():
                delta = (other.to(fast) - fast).abs() * 255
                print(
                    source,
                    effort,
                    h,
                    w,
                    label,
                    round(float(delta.mean()), 4),
                    round(float(delta.max()), 4),
                    flush=True,
                )
                if not delta.mean() < 1.5 or not delta.max() < 48:
                    raise ValueError("Different image")
        prior = TaigaDecoder.from_effort(source, effort, mask_partial=False).accelerated()
        torch.testing.assert_close(prior.decode(z, noise=noise), fast, atol=0, rtol=0)
        print(source, effort, "aligned identical", flush=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "cuda", "h3", "flux"))
    args = parser.parse_args()
    if args.mode in ("cpu", "cuda"):
        windows(args.mode)
    else:
        decoders(args.mode)


if __name__ == "__main__":
    main()
