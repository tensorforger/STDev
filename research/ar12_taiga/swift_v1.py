"""Compact low-effort decoders with an optional native-resolution branch and Ay initialization."""

from typing import TYPE_CHECKING

import torch
from conditioned_v1 import alignment, teacher
from lite_v1 import Lite, decode, renderer, stack
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY
from stdev.pipelines.ayvae.translator import align
from stdev.pipelines.taiga.tiles import Footprint
from stdev.vaes.steppe_rgba_vae import SteppeRGBADecoder

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["Swift", "build", "decode", "initialize", "renderer"]


class Swift(Lite):
    """Spend additional capacity before upsampling and restrict fine-grid convolutions."""

    def __init__(
        self,
        source: str,
        native_depth: int = 0,
        native_width: int = 192,
        fine_depth: int = 0,
        kernel: int = 3,
        **settings: object,
    ) -> None:
        super().__init__(source, **settings)
        self.source = source
        if kernel not in (3, 5):
            raise ValueError(kernel)
        if self.direct and fine_depth:
            raise ValueError("A direct readout has no fine stage")
        if kernel == 5:
            first = self.stem[0]
            self.stem[0] = nn.Conv2d(first.in_channels, first.out_channels, 5, padding=2)
        width = self.trunk[1].out_channels
        self.native = None
        if native_depth:
            self.native = nn.Sequential(
                nn.Identity() if source == "h3" else nn.PixelUnshuffle(2),
                nn.Conv2d(24 if source == "h3" else 128, native_width, 3, padding=1),
                stack("short", native_depth, native_width),
                nn.SiLU(),
                nn.Conv2d(native_width, 4 * width, 1),
                nn.PixelShuffle(2),
            )
            nn.init.zeros_(self.native[-2].weight)
            nn.init.zeros_(self.native[-2].bias)
        self.fine_blocks = nn.Identity()
        if fine_depth:
            self.fine_blocks = stack("short", fine_depth, self.upsample[6].in_channels)
        extra = self.stride * (kernel // 2 - 1) + 2 * fine_depth * 2
        if native_depth:
            extra += 16 * (1 + 2 * native_depth)
        spacing = self.footprint.alignment
        self.footprint = Footprint(
            self.stride, spacing, self.footprint.margin + (extra + spacing - 1) // spacing * spacing
        )

    def local(self, codes: Tensor, descriptor: Tensor) -> Tensor:
        """[B,C,h,w] means and [B,2D,1,1] affine to signed RGB [B,3,H,W] at 8× or 16×."""
        gain, bias = descriptor.chunk(2, dim=1)
        features = self.stem(codes)
        if self.native is not None:
            features = features + self.native(codes)
        features = torch.addcmul(bias, features, 1 + gain)
        hidden = self.trunk(self.coarse(features))
        middle = self.detail(self.upsample[2](self.upsample[1](self.upsample[0](hidden))))
        if self.direct:
            return self.head(middle)
        fine = self.upsample[5](self.upsample[4](self.upsample[3](middle)))
        return self.upsample[7](self.upsample[6](self.fine_blocks(fine)))


def preview_input(
    codes: Tensor, readout: nn.Module, stats: dict[str, Tensor], alpha: Tensor
) -> Tensor:
    """Native means [B,C,h,w] and constant opacity [16] to preactivation [B,128,H/8,W/8]."""
    rgb = align(codes, stats) * stats["scale"] + stats["center"]
    opacity = alpha.reshape(1, -1, 1, 1).expand(len(rgb), -1, *rgb.shape[-2:])
    return readout[0](torch.cat((rgb, opacity), 1))


@torch.no_grad()
def compose(first: nn.Conv2d, readout: nn.Module, stats: dict[str, Tensor], alpha: Tensor) -> None:
    """Fold two spatial kernels into the 5×5 stem with one output group per subpixel phase.

    args:
        first: convolution acting on [B,C,h,w] native means
        readout: raw Ay preview with a 3×3 first projection
        stats: [32 or 128,C,3,3] ridge and matching bias, center and scale
        alpha: [16] raw interior opaque code
    """
    if first.kernel_size != (5, 5):
        raise ValueError("Exact interior composition requires a 5×5 kernel")
    factor = 2 if len(stats["kernel"]) == 128 else 1
    inputs = first.in_channels
    origin = torch.zeros(1, inputs, 9, 9, dtype=torch.float64)
    impulses = torch.eye(inputs, dtype=torch.float64)[:, :, None, None]
    deltas = functional.pad(impulses, (4, 4, 4, 4))
    response = preview_input(
        torch.cat((origin, deltas)),
        nn.Sequential(readout[0].double()),
        {key: value.double() for key, value in stats.items()},
        alpha.double(),
    )
    readout[0].float()
    phase = functional.pixel_unshuffle(response, factor)
    first.bias.copy_(phase[0, :, 4, 4])
    values = phase[1:, :, 2:7, 2:7] - phase[:1, :, 2:7, 2:7]
    first.weight.copy_(values.transpose(0, 1).flip(-1, -2))


def preview() -> nn.Module:
    path = EXPORTS_DIRECTORY / "steppe_rgba_decoder_vae_preview_v1_bf16.safetensors"
    return SteppeRGBADecoder(path, device="cpu", dtype=torch.float32).decoder


@torch.no_grad()
def import_preview(model: Swift, stats: dict[str, Tensor]) -> None:
    """Specialize the two-tone joint preview at its interior opaque code, keeping all 12 RGB phases."""
    if model.direct:
        raise ValueError("Use the progressive preview for transfer")
    decoder = preview()
    _, alpha = teacher()
    compose(model.stem[0], decoder, stats, alpha)
    for local, original in [
        (model.trunk[1], decoder[2]),
        (model.upsample[0], decoder[4]),
        (model.upsample[3], decoder[7]),
    ]:
        local.load_state_dict(original.state_dict(), strict=True)
    model.upsample[6].weight.copy_(decoder[10].weight[:12])
    model.upsample[6].bias.copy_(decoder[10].bias[:12])
    nn.init.zeros_(model.context.project[-1].weight)
    nn.init.zeros_(model.context.project[-1].bias)


def build(plan: "Plan", initialize: bool) -> Swift:
    model = Swift(plan.source, **plan.network)
    if initialize and plan.initial is None and plan.options.get("transfer", False):
        count = plan.options.get("calibration")
        if count:
            path = (
                ANALYSIS_OUTPUTS_DIRECTORY
                / "ar12_taiga"
                / "alignment"
                / f"{plan.source}_{count}.safetensors"
            )
            stats = load_file(path)
        else:
            stats = alignment(plan.source)
        import_preview(model, stats)
    return model


def initialize(model: Swift, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Load a compact parent, allowing new identity blocks or replacement of a progressive readout."""
    if model.stem[0].kernel_size == (5, 5) and weights["stem.0.weight"].shape[-1] == 3:
        weights["stem.0.weight"] = functional.pad(weights["stem.0.weight"], (1, 1, 1, 1))
    missing, extra = model.load_state_dict(weights, strict=False)
    allowed = ("coarse.", "detail.", "head.", "native.", "fine_blocks.")
    if any(not key.startswith(allowed) for key in missing):
        raise ValueError((plan.name, missing))
    if extra and (
        not model.direct or any(not key.startswith(("upsample.3.", "upsample.6.")) for key in extra)
    ):
        raise ValueError((plan.name, extra))
