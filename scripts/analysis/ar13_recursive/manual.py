"""Fingerprint the exported default path separately from the user-enabled HFF branch."""

import hashlib
from collections.abc import Callable, Iterable

import torch
from torch import Tensor

PROJECTION = "conditioning.hff_projection."


def default_digest(names: Iterable[str], get: Callable[[str], Tensor]) -> str:
    """Hash exact dense CPU tensor bytes and metadata for every unconditionally active parameter."""
    digest = hashlib.sha256()
    count = 0
    for name in sorted(names):
        key = name.removeprefix("ema.")
        if key.startswith(("stats.", PROJECTION)):
            continue
        value = get(name).detach().cpu().contiguous()
        digest.update(f"{key} {value.dtype} {tuple(value.shape)}\n".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy())
        count += 1
    if count == 0:
        raise ValueError("Empty unconditioned model")
    return digest.hexdigest()
