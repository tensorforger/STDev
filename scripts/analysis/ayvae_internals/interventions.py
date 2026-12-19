"""Single-component interventions in a private eager copy of the AyVAE upscaler."""

import math
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from torch import nn

from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.pretrain.config import read_json
from stdev.pipelines.flux2.model import TransformerBlock, shifted_window_mask, window_partition

PHASE_HEADS = ("B05.H17", "B06.H10", "B07.H03", "B08.H14", "B09.H09", "B11.H09", "B12.H06")
PHASE_SET = "+".join(PHASE_HEADS)
ALTERNATIVES = ("uniform", "same", "opposite", "positional", "content", "restrict")


def group_cases(directory: Path) -> list[str]:
    """Recover the frozen joint interventions chosen before the second half of the sweep."""
    groups = read_json(directory / "selection.json")["groups"]
    return ["+".join(heads) for heads in groups.values()]


def replacement(
    block: TransformerBlock, output: torch.Tensor, start: int, stop: int, method: str
) -> torch.Tensor:
    """From shifted [B,H,W,3D] QKV to replacement [B,windows,64,d] head values with the real mask."""
    _, height, width, _ = output.shape
    q, k, v = output.chunk(3, dim=-1)
    values = window_partition(v[..., start:stop])
    if not block.shift and method == "uniform":
        return values.float().mean(2, keepdim=True).to(values.dtype)
    valid = (
        shifted_window_mask(height, width, block.shift, values.device)
        if block.shift
        else torch.ones((1, 64, 64), dtype=torch.bool, device=values.device)
    )
    if method in ("same", "opposite", "restrict"):
        indices = torch.arange(64, device=values.device)
        phases = 2 * ((indices // 8) % 2) + indices % 2
        distance = phases[:, None] ^ phases[None, :]
        valid = valid & (distance == (3 if method == "opposite" else 0))
    if method in ("uniform", "same", "opposite"):
        weight = valid.float() / valid.sum(-1, keepdim=True)
    else:
        assert stop - start == block.head_dim
        if method == "positional":
            logits = torch.zeros((1, 64, 64), device=values.device)
        else:
            query = block.query_norm(window_partition(q[..., start:stop])).float()
            key = block.key_norm(window_partition(k[..., start:stop])).float()
            logits = (query @ key.transpose(-1, -2)) / math.sqrt(block.head_dim)
        if method != "content":
            logits = (
                logits
                + block.relative_bias[start // block.head_dim, block.relative_index]
                .to(q.dtype)
                .float()
            )
        weight = logits.masked_fill(~valid, -torch.inf).softmax(-1)
    return (weight @ values.float()).to(values.dtype)


def components(model: AyUpscaler) -> list[str]:
    """Use 1-based indices for both display and the serialized intervention names."""
    names = [f"S{i + 1}" for i in range(len(model.source_encoder.blocks))]
    for layer, block in enumerate(model.blocks, 1):
        base = f"B{layer:02d}"
        names.extend([base, base + ".A", base + ".F"])
        names.extend(f"{base}.H{head:02d}" for head in range(1, block.heads + 1))
    return names


def bypass(module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
    """Residual block input and output [B,H,W,D] or [B,C,h,w] to the unmodified input."""
    return inputs[0]


def silence(module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
    """Branch output [B,...,D] to zeros including its projection bias."""
    return torch.zeros_like(output)


def decode(name: str, method: str) -> tuple[str, str]:
    """Allow optional per-trial replacement rules in mixed experiments."""
    prefix, separator, suffix = name.partition("/")
    return (suffix, prefix) if separator else (name, method)


@contextmanager
def change(model: AyUpscaler, name: str, method: str = "zero") -> Iterator[None]:
    """Remove one update, preserving the output projection bias for single-head edits."""
    name, method = decode(name, method)
    if "+" in name:
        with ExitStack() as stack:
            for part in name.split("+"):
                stack.enter_context(change(model, part, method))
            yield
        return
    extra = None
    base, _, part = name.partition(".")
    if base.startswith("S"):
        handle = model.source_encoder.blocks[int(base[1:]) - 1].register_forward_hook(bypass)
    else:
        block = model.blocks[int(base[1:]) - 1]
        if not part:
            handle = block.register_forward_hook(bypass)
        elif part == "A":
            handle = block.attention_output.register_forward_hook(silence)
        elif part == "F":
            handle = block.feed_forward_output.register_forward_hook(silence)
        elif part[0] in ("H", "N"):
            module = block.attention_output if part.startswith("H") else block.feed_forward_output
            size = block.head_dim if part.startswith("H") else 1
            if part == "H*":
                size = stop = module.in_features
            else:
                stop = int(part[1:]) * size
            assert size <= stop <= module.in_features
            substitute = None
            if method in ALTERNATIVES:
                assert part.startswith("H")

                def route(projection: nn.Module, args: tuple, output: torch.Tensor) -> None:
                    """Change the selected routing weights using the actual [B,H,W,3D] projection."""
                    nonlocal substitute
                    substitute = replacement(block, output, stop - size, stop, method)

                extra = block.qkv.register_forward_hook(route)

            def modify(layer: nn.Module, inputs: tuple) -> tuple[torch.Tensor]:
                """Change a slice of [B,windows,64,D] head values or [B,H,W,F] GELU activations."""
                value = inputs[0].clone()
                target = value[..., stop - size : stop]
                if method == "zero":
                    target.zero_()
                elif method == "mean":
                    target.copy_(target.float().mean((1, 2), keepdim=True))
                elif method == "shift":
                    target.copy_(target.roll(target.shape[1] // 2, 1))
                elif method in ALTERNATIVES:
                    target.copy_(substitute)
                elif method != "identity":
                    raise ValueError(method)
                return (value,)

            handle = module.register_forward_pre_hook(modify)
        else:
            raise ValueError(name)
    try:
        yield
    finally:
        handle.remove()
        if extra is not None:
            extra.remove()
