"""Warm-start native conditional flow with a fixed alignment and a frozen Ay readout."""

import json
from typing import TYPE_CHECKING

import torch
from bridge_v1 import transfer_readout
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor

from stdev.paths import TRAINING_RUNS_DIRECTORY
from stdev.pipelines.taiga.transport import Transport
from stdev.weights import weight_path

if TYPE_CHECKING:
    from interface import Decoder, Plan


def original(
    source: str, variant: str = "base"
) -> tuple[dict, dict[str, Tensor], dict[str, Tensor]]:
    """Read a released or internal flow and its paired normalization."""
    if variant == "base":
        path = weight_path(f"steppe_{source}_to_ay_base")
        with safe_open(path, framework="pt") as file:
            config = json.loads(file.metadata()["steppe.model_config"])
    elif source == "flux" and variant == "quality":
        path = TRAINING_RUNS_DIRECTORY / "ayvae_flux_v1_quality" / "final.safetensors"
        with safe_open(path, framework="pt") as file:
            config = json.loads(file.metadata()["translator"])["config"]
    else:
        raise ValueError((source, variant))
    state = load_file(path)
    stats = {k[6:]: state.pop(k).float() for k in list(state) if k.startswith("stats.")}
    return config, state, stats


@torch.no_grad()
def initialize_flow(model: Transport, variant: str = "base") -> None:
    """Load exactly the matched translator and freeze its residual coordinate system."""
    _, state, stats = original(model.source, variant)
    model.predictor.load_state_dict(state, strict=True)
    model.align.weight.copy_(stats["kernel"])
    model.align.bias.copy_(stats["bias"])
    for name in ("std", "scale", "center"):
        getattr(model, name).copy_(stats[name])
    transfer_readout(model)


def build(plan: "Plan", initialize: bool) -> Transport:
    model = Transport(plan.source, **plan.network)
    if initialize and plan.initial is None:
        initialize_flow(model, plan.options.get("pretrained", "base"))
    model.align.requires_grad_(False)
    model.rgb.requires_grad_(False)
    model.predictor.conditioning.hff_projection.requires_grad_(False)
    return model


def decode(
    model: Transport, codes: Tensor, core: int = 0, destination: torch.device | str | None = None
) -> Tensor:
    """Clean native means [B,C,h,w] to [B,3,H,W] floating RGB in nominal [0,1]."""
    return model.decode(codes, core, destination)


def renderer(model: Transport, plan: "Plan") -> tuple["Decoder", dict]:
    from references import split

    model.eval().requires_grad_(False).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    sampler = f"{model.calls} calls, shift {model.shift}, correction {model.correction}"
    return split(model.decode, 2), dict(sampler=sampler, noise=model.noise)
