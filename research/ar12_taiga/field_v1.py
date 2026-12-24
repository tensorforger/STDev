"""Test an additive coarse spatial field and decoder-only initialization from a short calibration."""

from typing import TYPE_CHECKING

import torch
from conditioned_v1 import fuse, teacher
from multiscale_v1 import crop_spatial
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.direct import Direct
from stdev.weights import weight_path

if TYPE_CHECKING:
    from interface import Decoder, Plan

DEFAULTS = dict(kind="window", width=384, depth=4, middle=192, fine=96, condition=True)


def rename(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Map original conditioned_v1 readout tensors onto the compact inference module names."""
    mapping = {
        "coarse.0": "upsample.0",
        "coarse_block": "upsample.2",
        "detail.0": "upsample.3",
        "detail_block": "upsample.5",
        "output.0": "upsample.6",
    }
    output = {}
    for key, weight in state.items():
        key = next(
            (new + key[len(old) :] for old, new in mapping.items() if key.startswith(old + ".")),
            key,
        )
        if key in output:
            raise ValueError(key)
        output[key] = weight
    return output


class Adapted(Direct):
    """Compute native global and spatial context before crop selection."""

    def decode_crop(self, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Local and full native NCHW codes with [B,2] pixel offsets to signed RGB [B,3,H,W]."""
        field = self.spatial(frame)
        if field is not None:
            height, width = (value * self.stride // 16 for value in codes.shape[-2:])
            field = crop_spatial(field, origins, height, width, 16)
        return self.local(codes, self.context(frame), field)


@torch.no_grad()
def initialize_readout(model: Adapted, count: int) -> None:
    """Import Ay Medium from the decoder and a training-only affine projection."""
    path = (
        ANALYSIS_OUTPUTS_DIRECTORY
        / "ar12_taiga"
        / "alignment"
        / f"{model.source}_{count}.safetensors"
    )
    readout, alpha = teacher()
    fuse(model.stem[0], readout, load_file(path), alpha)
    model.trunk.load_state_dict(readout[1].state_dict())
    for i in range(6):
        model.upsample[i].load_state_dict(readout[2 + i].state_dict())
    model.upsample[6].weight.copy_(readout[8].weight[:12])
    model.upsample[6].bias.copy_(readout[8].bias[:12])
    nn.init.zeros_(model.context.project[-1].weight)
    nn.init.zeros_(model.context.project[-1].bias)


def build(plan: "Plan", initialize: bool) -> Adapted:
    model = Adapted(plan.source, **(DEFAULTS | plan.network))
    if initialize:
        if plan.initial is None:
            initialize_readout(model, plan.options["calibration"])
        if model.field is not None:
            variant = plan.options.get("field_init", "random")
            if variant in ("1step", "base"):
                with safe_open(
                    weight_path(f"steppe_{plan.source}_to_ay_{variant}"), framework="pt"
                ) as source:
                    prefix = "source_encoder."
                    state = {
                        name: source.get_tensor(prefix + name)
                        for name in model.field.state_dict()
                        if not name.startswith("output.")
                    }
                missing, extra = model.field.load_state_dict(state, strict=False)
                if extra or set(missing) != {"output.weight", "output.bias"}:
                    raise ValueError(missing, extra)
            elif variant != "random":
                raise ValueError(variant)
            nn.init.zeros_(model.field.output.weight)
            nn.init.zeros_(model.field.output.bias)
    return model


def initialize(model: Adapted, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Continue a direct model with either all or none of the spatial branch's weights."""
    missing, extra = model.load_state_dict(rename(weights), strict=False)
    allowed = {name for name in model.state_dict() if name.startswith("field.")}
    if extra or (missing and set(missing) != allowed):
        raise ValueError(plan.name, missing, extra)


def decode(
    model: Adapted, codes: Tensor, core: int = 0, destination: torch.device | str | None = None
) -> Tensor:
    """Normalized NCHW means to [B,3,H,W] FP32 RGB in nominal unit range."""
    return model.decode(codes, core, destination)


def renderer(model: Adapted, plan: "Plan") -> tuple["Decoder", dict]:
    from references import split

    model.eval().requires_grad_(False).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    return split(model.decode, 4), {}
