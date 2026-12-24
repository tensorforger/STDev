"""Preserve a trained preview under widening or fit a single-stage replacement for its last layers."""

import hashlib
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from swift_v1 import Swift, build, decode, renderer
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]


def copy_prefix(destination: Tensor, source: Tensor, groups: int = 1) -> None:
    """Preserve each old output channel and remove its dependence on any new input channels.

    args:
        destination: new [groups*D,...] bias or kernel, optionally including new inputs
        source: original [groups*C,...] tensor with C <= D and equal spatial shape
        groups: two for a concatenated gain and bias, one for convolutions and subpixel groups
    """
    if source.ndim != destination.ndim or source.shape[2:] != destination.shape[2:]:
        raise ValueError((source.shape, destination.shape))
    if any(a > b for a, b in zip(source.shape, destination.shape, strict=True)):
        raise ValueError("Widening cannot remove existing channels")
    old = source.unflatten(0, (groups, -1))
    selected = destination.unflatten(0, (groups, -1))[:, : old.shape[1]]
    if source.ndim > 1:
        selected[:, :, source.shape[1] :].zero_()
        selected = selected[:, :, : source.shape[1]]
    selected.copy_(old)


@torch.no_grad()
def initialize(model: Swift, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Extend a short-convolution preview using its previous kernels, biases and global context."""
    if plan.network.get("block", "short") != "short":
        raise ValueError("Preserving LayerNorm with a changed width requires a different transform")
    if count := plan.options.get("collapse"):
        if not model.direct or plan.initial is None or "upsample.3.weight" not in weights:
            raise ValueError("Fit one projection from a progressive parent")
        base = RESEARCH_OUTPUTS_DIRECTORY / "ar12_taiga" / f"run_{plan.initial:04d}"
        with (base / "checkpoints" / f"{plan.checkpoint}.safetensors").open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        path = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment"
        weights = {
            key: value
            for key, value in weights.items()
            if not key.startswith(("upsample.3.", "upsample.6.", "fine_blocks."))
        }
        with safe_open(
            path / f"preview_{plan.initial:04d}_{count}.safetensors", framework="pt"
        ) as file:
            if file.metadata()["parent_sha256"] != digest:
                raise ValueError("The calibration and the parent must use identical weights")
            for key in ("weight", "bias"):
                weights["head.0." + key] = file.get_tensor(key)
    target = model.state_dict()
    allowed = ("coarse.", "detail.", "native.", "fine_blocks.")
    missing = set(target) - set(weights)
    if (set(weights) - set(target)) or any(not name.startswith(allowed) for name in missing):
        raise ValueError((plan.name, missing, set(weights) - set(target)))
    for name, original in weights.items():
        if name.startswith("coarse.") and ".branch." not in name:
            raise ValueError("Use an existing short residual path as the parent")
        value = target[name]
        if name == "stem.0.weight" and original.shape[-1] == 3 and value.shape[-1] == 5:
            original = functional.pad(original, (1, 1, 1, 1))
        groups = 2 if name.startswith("context.project.2.") else 1
        copy_prefix(value, original, groups)
