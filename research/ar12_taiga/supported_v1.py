"""Use real neighboring native latents for training crops while retaining true image boundaries."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from bridge_v1 import Adapted as Bridge
from bridge_v1 import renderer as bridge_renderer
from field_v1 import DEFAULTS, rename
from field_v1 import Adapted as Direct
from field_v1 import renderer as direct_renderer
from multiscale_v1 import crop_spatial
from torch import Tensor, stack
from transport_v1 import decode
from transport_v1 import renderer as flow_renderer
from transport_v3 import WithNative

if TYPE_CHECKING:
    from interface import Decoder, Plan

__all__ = ["build", "decode", "initialize", "renderer", "supported_crop"]


def supported_crop(
    render: Callable[[Tensor, Tensor, Tensor], Tensor],
    codes: Tensor,
    frame: Tensor,
    origins: Tensor,
    stride: int,
    margin: int,
) -> Tensor:
    """Render a wider local region, clamping the entire rectangle at the frame boundary.

    args:
        render: local and full normalized codes plus pixel origins to signed RGB
        codes: original supervised crop [B,C,h,w] of the input
        frame: full normalized means [B,C,H/s,W/s], stride s of 8 or 16
        origins: pixel offsets [B,2], int64 and aligned to 64 pixels
        stride: spatial size of a native cell in pixels
        margin: extra context on each side in pixels, a multiple of 64
    returns:
        prediction: [B,3,h*s,w*s] signed RGB at the original origins
    """
    height, width = (n * stride for n in codes.shape[-2:])
    rows, cols = (n * stride for n in frame.shape[-2:])
    if margin < 0 or margin % 64 or stride not in (8, 16) or height > rows or width > cols:
        raise ValueError((margin, stride, codes.shape, frame.shape))
    if not margin or (height, width) == (rows, cols):
        return render(codes, frame, origins)
    enlarged_h = min(rows, height + 2 * margin)
    enlarged_w = min(cols, width + 2 * margin)
    if (rows - enlarged_h) % 64 or (cols - enlarged_w) % 64:
        raise ValueError("The extended crop must preserve the original window phase")
    starts = (origins - margin).clamp_min(0)
    top = starts[:, 0].clamp_max(rows - enlarged_h)
    left = starts[:, 1].clamp_max(cols - enlarged_w)

    selected = stack((top, left), dim=1)
    region = crop_spatial(frame, selected, enlarged_h // stride, enlarged_w // stride, stride)
    prediction = render(region, frame, selected)
    return crop_spatial(prediction, origins - selected, height, width, 1)


class Supported:
    """Keep training-only support outside model state and all inference methods."""

    margin: int
    stride: int

    def decode_crop(self, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Local/full normalized NCHW codes and pixel offsets [B,2] to signed RGB [B,3,H,W]."""
        return supported_crop(super().decode_crop, codes, frame, origins, self.stride, self.margin)


class SupportedFlow(Supported, WithNative):
    """Transport using the original full-frame features and extra spatial support."""


class SupportedBridge(Supported, Bridge):
    """One-call readout with the same support and crop origin convention."""


class SupportedDirect(Supported, Direct):
    """Direct readout with a full-frame descriptor and a wider local input."""


def network(plan: "Plan") -> tuple[str, dict]:
    """Resolve a previously trained architecture with no additional inference weights."""
    base = plan.options["basis"]
    if base in ("bridge", "transport"):
        return base, plan.network
    if base == "direct":
        if plan.effort == "low":
            defaults = dict(kind="preview", width=128, depth=2, middle=64, fine=32)
        else:
            defaults = DEFAULTS
        return base, defaults | plan.network
    raise ValueError(base)


def build(plan: "Plan", initialize: bool) -> SupportedFlow | SupportedBridge | SupportedDirect:
    """Continue an unchanged decoder with an adjustable training border."""
    if initialize and plan.initial is None:
        raise ValueError("Select a trained parent")
    kind, options = network(plan)
    if kind == "transport":
        model = SupportedFlow(
            plan.source, gradient_calls=plan.options.get("gradient_calls", 1), **options
        )
        model.align.requires_grad_(False)
        model.predictor.requires_grad_(model.gradient_calls > 0)
        model.predictor.conditioning.hff_projection.requires_grad_(False)
    elif kind == "bridge":
        model = SupportedBridge(plan.source, **options)
    else:
        model = SupportedDirect(plan.source, **options)
    model.margin = plan.options["margin"]
    return model


def initialize(
    model: SupportedFlow | SupportedBridge | SupportedDirect,
    weights: dict[str, Tensor],
    plan: "Plan",
) -> None:
    """Keep all parent tensors, accounting for the earliest WiT parameter names."""
    if isinstance(model, SupportedDirect) and model.kind == "window":
        weights = rename(weights)
    model.load_state_dict(weights, strict=True)


def renderer(
    model: SupportedFlow | SupportedBridge | SupportedDirect, plan: "Plan"
) -> tuple["Decoder", dict]:
    if isinstance(model, SupportedFlow):
        return flow_renderer(model, plan)
    if isinstance(model, SupportedBridge):
        return bridge_renderer(model, plan)
    return direct_renderer(model, plan)
