"""Transfer a trained pyramid into models with a normalized global feature grid."""

from typing import TYPE_CHECKING

import torch
from multiscale_v1 import crop_spatial
from pyramid_v1 import Pyramid
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.taiga.tiles import Footprint, tiled_rgb

if TYPE_CHECKING:
    from interface import Decoder, Plan


class NormalizedBlock(nn.Module):
    """Coarse residual block with whole-frame GroupNorm statistics."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.GroupNorm(16, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(16, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        """[B,C,H,W] features to a residual of identical shape, C a multiple of 16."""
        return hidden + 0.5 * self.branch(hidden)


class CompressedAttention(nn.Module):
    """At most 32 × 32 keys and values for the complete image, including large frames."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 64:
            raise ValueError(channels)
        self.norm = nn.GroupNorm(16, channels)
        self.query = nn.Conv2d(channels, channels, 1)
        self.key_value = nn.Conv2d(channels, 2 * channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)

    @staticmethod
    def heads(values: Tensor) -> Tensor:
        """[B,C,H,W] to [B,C/64,H*W,64] queries, keys or values."""
        return values.flatten(2).unflatten(1, (-1, 64)).transpose(-1, -2)

    def forward(self, hidden: Tensor) -> Tensor:
        """[B,C,H,W] features with global attention, C a multiple of 64."""
        size = tuple(min(32, length) for length in hidden.shape[-2:])
        normalized = self.norm(hidden)
        pooled = functional.adaptive_avg_pool2d(normalized, size)
        query = self.heads(self.query(normalized))
        key, value = self.key_value(pooled).chunk(2, 1)
        attended = functional.scaled_dot_product_attention(
            query, self.heads(key), self.heads(value)
        )
        result = attended.transpose(-1, -2).reshape_as(hidden)
        return hidden + self.project(result.contiguous(memory_format=torch.channels_last))


class EnhancedPyramid(Pyramid):
    """Compute global features once, select the matching subgrid and refine at stride eight."""

    def __init__(
        self,
        source: str,
        global_kind: str = "grid",
        global_width: int = 128,
        global_depth: int = 2,
        **network: object,
    ) -> None:
        super().__init__(source, **network)
        self.global_kind = global_kind
        width = self.stem[0].out_channels // (4 if source == "h3" else 1)
        channels = 128 if source == "flux" else 24
        layers = [
            nn.PixelUnshuffle(2) if source == "flux" else nn.Identity(),
            nn.Conv2d(channels, global_width, 3, padding=1),
        ]
        if global_kind == "statistics":
            self.map = nn.Sequential(*layers, nn.SiLU())
            self.adjust = nn.Sequential(
                nn.Linear(2 * global_width, 4 * global_width),
                nn.SiLU(),
                nn.Linear(4 * global_width, 2 * width),
            )
            last = self.adjust[-1]
        elif global_kind in ("grid", "attention"):
            layers.extend(NormalizedBlock(global_width) for _ in range(global_depth))
            if global_kind == "attention":
                layers.append(CompressedAttention(global_width))
            layers.extend([nn.GroupNorm(16, global_width), nn.SiLU()])
            self.map = nn.Sequential(*layers)
            self.adjust = nn.Sequential(nn.Conv2d(global_width, 4 * width, 1), nn.PixelShuffle(2))
            last = self.adjust[0]
        else:
            raise ValueError(global_kind)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def condition(self, frame: Tensor) -> tuple[Tensor, Tensor | None]:
        """Full clean [B,C,h,w] means to [B,2D,1,1] affine and optional [B,G,H/16,W/16] map."""
        descriptor = self.context(frame)
        grid = self.map(frame)
        if self.global_kind != "statistics":
            return descriptor, grid
        mean = grid.mean((2, 3), dtype=torch.float32)
        square = grid.float().square().mean((2, 3))
        deviation = (square - mean.square()).clamp_min(1e-6).sqrt()
        summary = torch.cat((mean, deviation), 1).to(grid.dtype)
        return descriptor + self.adjust(summary)[:, :, None, None], None

    def render(self, codes: Tensor, descriptor: Tensor, grid: Tensor | None) -> Tensor:
        """[B,C,h,w] region, [B,2D,1,1] global affine and local slice of full map to signed RGB."""
        gain, bias = descriptor.chunk(2, 1)
        hidden = torch.addcmul(bias, self.stem(codes), 1 + gain)
        if grid is not None:
            hidden = hidden + self.adjust(grid)
        return self.upsample(self.trunk(hidden))

    def decode_crop(self, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Clean local/full NCHW means and aligned [B,2] pixel origins to signed RGB [B,3,H,W]."""
        descriptor, grid = self.condition(frame)
        if grid is not None:
            h, w = (value * self.stride // 16 for value in codes.shape[-2:])
            grid = crop_spatial(grid, origins, h, w, 16)
        return self.render(codes, descriptor, grid)

    def forward(self, codes: Tensor, frame: Tensor | None = None) -> Tensor:
        """[B,C,h,w] full clean means to signed RGB [B,3,H,W], stride 8 or 16."""
        if frame is not None and codes.shape != frame.shape:
            raise ValueError("Spatial training crops require origins")
        return self.render(codes, *self.condition(codes if frame is None else frame))


def initialize(model: EnhancedPyramid, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Transfer matching parameter tensors, requiring a full existing pyramid and no unexpected keys."""
    missing, extra = model.load_state_dict(weights, strict=False)
    allowed = {key for key in model.state_dict() if key.startswith(("map.", "adjust."))}
    if extra or (missing and set(missing) != allowed):
        raise ValueError((missing, extra, plan.name))


def build(plan: "Plan", initialize: bool) -> EnhancedPyramid:
    return EnhancedPyramid(plan.source, **plan.network)


def decode(
    model: EnhancedPyramid,
    codes: Tensor,
    core: int = 0,
    destination: torch.device | str | None = None,
) -> Tensor:
    """[B,24,h,w] H3 or [B,32,h,w] FLUX means to [B,3,H,W] unit RGB with one shared feature grid."""
    inputs = codes.to(dtype=next(model.parameters()).dtype, memory_format=torch.channels_last)
    if model.stride == 8 and any(dimension % 2 for dimension in inputs.shape[-2:]):
        raise ValueError("FLUX.2 requires even spatial dimensions")
    if core == 0:
        result = model(inputs).float() * 0.5 + 0.5
        return result if destination is None else result.to(destination)
    descriptor, grid = model.condition(inputs)
    footprint = Footprint.pyramid(model.stride, model.kind, model.depth)

    def predict(local: Tensor, top: int, left: int) -> Tensor:
        """A local NCHW code region with pixel coordinates to the corresponding nominal unit RGB."""
        block = None
        if grid is not None:
            height, width = (value * model.stride // 16 for value in local.shape[-2:])
            y, x = top // 16, left // 16
            block = grid[..., y : y + height, x : x + width].contiguous(
                memory_format=torch.channels_last
            )
        pixels = model.render(
            local.contiguous(memory_format=torch.channels_last), descriptor, block
        )
        return pixels.float() * 0.5 + 0.5

    return tiled_rgb(inputs, predict, footprint, core, destination)


def renderer(model: EnhancedPyramid, plan: "Plan") -> tuple["Decoder", dict]:
    from references import split

    model.eval().requires_grad_(False).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    return split(lambda codes: decode(model, codes), 4), {}
