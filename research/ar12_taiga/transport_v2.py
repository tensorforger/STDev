"""Transfer a large context path or fine-tune the flow decoder with an RGB objective."""

import hashlib
from typing import TYPE_CHECKING

import torch
from bridge_v1 import transfer_readout
from multiscale_v1 import crop_spatial
from safetensors import safe_open
from torch import Tensor
from transport_v1 import decode, initialize_flow, original, renderer

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, TRAINING_RUNS_DIRECTORY
from stdev.pipelines.taiga.transport import Transport
from stdev.weights import weight_path

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["Trainable", "build", "decode", "renderer"]


class Trainable(Transport):
    """Expose a supervised crop with shared frame statistics and independently sampled texture."""

    def __init__(self, source: str, gradient_calls: int = 0, **network: object) -> None:
        super().__init__(source, **network)
        if not 0 <= gradient_calls <= self.calls:
            raise ValueError(gradient_calls)
        self.gradient_calls = gradient_calls
        self.register_buffer("temperature", torch.tensor(float(self.noise)), persistent=False)

    def decode_crop(self, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Normalized local and frame NCHW means and [B,2] pixel offsets to signed RGB [B,3,H,W]."""
        height, width = (size * self.stride // 16 for size in codes.shape[-2:])
        grid = crop_spatial(self.context(frame), origins, height, width, 16)
        shared = self.guidance(grid)
        base = crop_spatial(self.base(frame), origins, height * 2, width * 2, 8)
        noise = torch.randn(base.shape, device=base.device, dtype=torch.float32) * self.temperature
        generated = self.sample(base, shared, noise, gradient_calls=self.gradient_calls)
        return self.rgb(generated.to(dtype=codes.dtype, memory_format=torch.channels_last))


@torch.no_grad()
def from_flux(model: Trainable, count: int) -> None:
    """Replace the 128-channel packed FLUX.2 projection with a calibrated 24-channel H3 convolution."""
    if model.source != "h3":
        raise ValueError(model.source)
    _, state, stats = original("flux", "quality")
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment"
    file = folder / f"h3_large_context_{count}.safetensors"
    parent = TRAINING_RUNS_DIRECTORY / "ayvae_flux_v1_quality" / "final.safetensors"
    with parent.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    with safe_open(file, framework="pt") as context:
        if context.metadata()["teacher_sha256"] != fingerprint:
            raise ValueError("Context and flow weights must share the same teacher")
        for name in ("weight", "bias"):
            state["source_encoder.input_conv." + name] = context.get_tensor(name)
    model.predictor.load_state_dict(state, strict=True)
    with safe_open(weight_path("steppe_h3_to_ay_base"), framework="pt") as native:
        for name in ("center", "scale"):
            torch.testing.assert_close(stats[name], native.get_tensor("stats." + name).float())
        model.align.weight.copy_(native.get_tensor("stats.kernel"))
        model.align.bias.copy_(native.get_tensor("stats.bias"))
        for name in ("std", "center", "scale"):
            getattr(model, name).copy_(native.get_tensor("stats." + name))
    transfer_readout(model)


def build(plan: "Plan", initialize: bool) -> Trainable:
    """Initialize the pretrained conditional decoder, restoring all stored weights on continuation."""
    gradient_calls = plan.options.get("gradient_calls", 0)
    model = Trainable(plan.source, gradient_calls=gradient_calls, **plan.network)
    if initialize and plan.initial is None:
        variant = plan.options.get("pretrained", "base")
        if variant == "flux_transfer":
            from_flux(model, plan.options.get("calibration", 512))
        else:
            initialize_flow(model, variant)
    if initialize:
        velocity = plan.trainer == "latent_v1"
        model.rgb.requires_grad_(not velocity)
        model.align.requires_grad_(False)
        model.predictor.requires_grad_(velocity or gradient_calls > 0)
        model.predictor.conditioning.hff_projection.requires_grad_(False)
    return model
