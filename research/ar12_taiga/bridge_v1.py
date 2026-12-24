"""Initialize an end-to-end Taiga decoder from a fixed-time Steppe translator and an RGB readout."""

import json
from typing import TYPE_CHECKING

import torch
from conditioned_v1 import teacher
from multiscale_v1 import crop_spatial
from multitrain_v1 import train as multiscale_train
from reconstruction_v2 import Update
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn

from stdev.pipelines.ayvae.pretrain.config import TEACHER
from stdev.pipelines.ayvae.translator import Translator
from stdev.pipelines.flux2.model import ModelConfig
from stdev.pipelines.taiga.bridge import Bridge
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE
from stdev.weights import weight_path

if TYPE_CHECKING:
    from interface import Decoder, Plan


class Adapted(Bridge):
    """Keep the full-image group statistics when training a subregion."""

    def decode_crop(self, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Clean local/full NCHW means and pixel origins [B,2] to signed NCHW RGB."""
        grid = self.condition(frame)
        height, width = (size * self.stride // 16 for size in codes.shape[-2:])
        region = crop_spatial(grid, origins, height, width, 16)
        return self.predict(codes, region, self.noise_for(codes))


def load_original(source: str) -> tuple[Translator, dict[str, Tensor]]:
    """Restore the original released one-step transformer and training-only calibration."""
    path = weight_path(f"steppe_{source}_to_ay_1step")
    with safe_open(path, framework="pt") as file:
        config = ModelConfig(**json.loads(file.metadata()["steppe.model_config"]))
    state = load_file(path)
    stats = {k[6:]: state.pop(k).float() for k in list(state) if k.startswith("stats.")}
    packed = 24 if source == "h3" else None
    guided = "conditioning.guidance_projection.0.weight" in state
    model = Translator(config, guided, packed)
    model.load_state_dict(state, strict=True)
    return model.eval(), stats


def apply_affine(layer: nn.LayerNorm, shift: Tensor, scale: Tensor) -> None:
    """Bake a single [1,D] shift and scale pair into the LayerNorm output."""
    layer.weight.copy_(scale[0] + 1)
    layer.bias.copy_(shift[0])


def gate_output(layer: nn.Linear, gate: Tensor) -> None:
    """Bake a constant [1,D] per-channel output gate into the final linear map."""
    layer.weight.mul_(gate[0, :, None])
    layer.bias.mul_(gate[0])


def transfer_readout(model: Bridge) -> None:
    """Import the local RGB teacher or the RGB subspace of the opaque joint decoder."""
    if model.readout == "high":
        readout = SteppeRGBAVAE(TEACHER, device="cpu", dtype=torch.float32).model.rgb.decoder
        model.rgb.load_state_dict(readout.state_dict(), strict=True)
        return
    readout, alpha = teacher()
    state = readout.state_dict()
    for key in ("0", "condition"):
        kernel = state[key + ".weight"]
        state[key + ".bias"] = state[key + ".bias"] + kernel[:, 32:, 0, 0] @ alpha
        state[key + ".weight"] = kernel[:, :32]
    for name in ("8.weight", "8.bias"):
        state[name] = state[name][:12]
    model.rgb.load_state_dict(state, strict=True)


@torch.no_grad()
def transfer(
    model: Bridge, original: Translator, stats: dict[str, Tensor], indices: list[int] | None = None
) -> None:
    """Specialize to time one, null HFF and unit guidance. Optional pruning keeps the window phases."""
    zeros = torch.zeros(1)
    ones = torch.ones(1)
    args = (ones, zeros, zeros.bool())
    conditioning = (
        original.conditioning(*args, ones) if original.guided else original.conditioning(*args)
    )
    model.align.weight.copy_(stats["kernel"])
    model.align.bias.copy_(stats["bias"])
    for key in ("std", "scale", "center"):
        getattr(model, key).copy_(stats[key])
    model.context.load_state_dict(original.source_encoder.state_dict())
    model.start.load_state_dict(original.input_conv.state_dict())
    model.end.load_state_dict(original.output.state_dict())
    apply_affine(model.norm, *original.output_modulation(conditioning).chunk(2, -1))
    if indices is None:
        indices = list(range(len(original.blocks)))
    for current, index in zip(model.blocks, indices, strict=True):
        parent = original.blocks[index]
        if parent.shift != current.shift:
            raise ValueError((index, parent.shift, current.shift))
        values = {k: v for k, v in parent.state_dict().items() if not k.startswith("modulation.")}
        missing, extra = current.load_state_dict(values, strict=False)
        if extra or set(missing) != {"first.bias", "first.weight", "second.bias", "second.weight"}:
            raise ValueError((missing, extra))
        first, scale_a, gate_a, second, scale_b, gate_b = parent.modulation(conditioning).chunk(
            6, -1
        )
        apply_affine(current.first, first, scale_a)
        apply_affine(current.second, second, scale_b)
        gate_output(current.attention_output, gate_a)
        gate_output(current.feed_forward_output, gate_b)
    transfer_readout(model)


def build(plan: "Plan", initialize: bool) -> Adapted:
    model = Adapted(plan.source, **plan.network)
    if initialize and plan.initial is None:
        original, stats = load_original(plan.source)
        transfer(model, original, stats, plan.options.get("indices"))
    if initialize:
        tune = plan.options.get("tune", "all")
        if tune == "readout":
            model.requires_grad_(False)
            model.rgb.requires_grad_(True)
        elif tune == "bridge":
            model.rgb.requires_grad_(False)
        elif tune == "boundaries":
            model.blocks.requires_grad_(False)
        elif tune != "all":
            raise ValueError(tune)
    return model


class TextureUpdate(Update):
    """Disable the stochastic input only for the deterministic graph-capture comparisons."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        self.model.temperature.zero_()

    def schedule(self, steps: int, progress: float) -> float:
        self.model.temperature.fill_(self.model.noise)
        return super().schedule(steps, progress)


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=TextureUpdate)


def decode(
    model: Bridge, codes: Tensor, core: int = 0, destination: torch.device | str | None = None
) -> Tensor:
    """Normalized NCHW means to FP32 nominal unit RGB [B,3,H,W] with global context."""
    return model.decode(codes, core, destination)


def renderer(model: Bridge, plan: "Plan") -> tuple["Decoder", dict]:
    from references import split

    model.eval().requires_grad_(False).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    return split(model.decode, 2), dict(sampler="fixed RF readout", noise=model.noise)
