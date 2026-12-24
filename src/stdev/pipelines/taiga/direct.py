"""Single-pass inference from a clean native code with shared full-frame context."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.flux2.model import SourceEncoder
from stdev.pipelines.taiga.tiles import (
    Center,
    Footprint,
    tiled_centers,
    window_center,
    window_margin,
)
from stdev.pipelines.vae.decoder import Pyramid, Residual, Window


@dataclass(frozen=True)
class LatentSpace:
    """Geometry of a normalized native image posterior. Normalization stays with the native wrapper."""

    name: str
    channels: int
    stride: int

    def __post_init__(self) -> None:
        if not self.name or self.channels < 1 or self.stride not in (8, 16):
            raise ValueError((self.name, self.channels, self.stride))


SPACES = {space.name: space for space in (LatentSpace("h3", 24, 16), LatentSpace("flux", 32, 8))}


class Descriptor(nn.Module):
    """One global affine transform from a pooled stride-16 projection."""

    def __init__(self, space: LatentSpace, hidden: int, width: int) -> None:
        super().__init__()
        factor = 16 // space.stride
        self.reduce = nn.Sequential(
            nn.PixelUnshuffle(factor) if factor > 1 else nn.Identity(),
            nn.Conv2d(space.channels * factor**2, hidden, 1),
            nn.SiLU(),
        )
        self.project = nn.Sequential(
            nn.Linear(hidden, 2 * hidden), nn.SiLU(), nn.Linear(2 * hidden, 2 * width)
        )

    def forward(self, frame: Tensor) -> Tensor:
        """Normalized [B,C,h,w] means to one [B,2D,1,1] descriptor per frame."""
        values = self.reduce(frame).mean((2, 3), dtype=torch.float32)
        return self.project(values.to(frame.dtype))[:, :, None, None]

    def tiled(self, frame: Tensor, extent: int) -> Tensor:
        """Pool pointwise projections across the full image using tile-sized device buffers.

        args:
            frame: normalized CPU [B,C,h,w] codes in the projection dtype
            extent: maximum edge in native cells, aligned to a stride-16 site
        returns:
            affine: [B,2D,1,1] on the projection device
        """
        factor = getattr(self.reduce[0], "downscale_factor", 1)
        height, width = frame.shape[-2:]
        if (
            frame.device.type != "cpu"
            or extent <= 0
            or any(size % factor for size in (extent, height, width))
        ):
            raise ValueError("Use aligned CPU codes and a positive aligned extent")
        projection = self.reduce[1]
        total = torch.zeros(
            len(frame),
            projection.out_channels,
            device=projection.weight.device,
            dtype=torch.float32,
        )
        for top in range(0, height, extent):
            for left in range(0, width, extent):
                patch = frame[..., top : top + extent, left : left + extent]
                tile = patch.contiguous(memory_format=torch.channels_last).to(total.device)
                total.add_(self.reduce(tile).sum((2, 3), dtype=torch.float32))
        values = total / ((height // factor) * (width // factor))
        return self.project(values.to(frame.dtype))[:, :, None, None]


class ShortResidual(nn.Module):
    def __init__(self, width: int, branch: int = 0) -> None:
        super().__init__()
        hidden = branch or width
        self.branch = nn.Sequential(
            nn.Conv2d(width, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, width, 3, padding=1),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Add a compact branch to [B,D,h,w] without changing its layout or shape."""
        return torch.add(features, self.branch(features), alpha=0.25)


def blocks(kind: str, count: int, width: int, branch: int = 0) -> nn.Sequential:
    if kind == "window":
        return nn.Sequential(*(Window(width, (i % 2) * 4) for i in range(count)))
    if kind in ("conv", "normalized"):
        return nn.Sequential(*(Residual(width) for _ in range(count)))
    if kind == "short":
        return nn.Sequential(*(ShortResidual(width, branch) for _ in range(count)))
    raise ValueError(kind)


class Direct(nn.Module):
    """A local subpixel renderer with a common global affine for every output tile."""

    def __init__(
        self,
        source: str | LatentSpace,
        kind: str,
        width: int,
        depth: int,
        middle: int,
        fine: int,
        context: int = 128,
        condition: bool = False,
        block: str = "short",
        mid_depth: int = 0,
        direct: bool = False,
        native_depth: int = 0,
        native_width: int = 192,
        fine_depth: int = 0,
        kernel: int = 3,
        field_width: int = 0,
        field_depth: int = 2,
        packed: bool = False,
        skip_trunk: bool = False,
        branch: int = 0,
    ) -> None:
        super().__init__()
        space = SPACES.get(source) if isinstance(source, str) else source
        if not isinstance(space, LatentSpace) or kind not in ("preview", "window", "conv"):
            raise ValueError((source, kind))
        if space.name in SPACES and SPACES[space.name] != space:
            raise ValueError(f"Incorrect geometry for {space.name}")
        if kind != "preview" and (
            mid_depth or direct or native_depth or fine_depth or kernel != 3 or skip_trunk
        ):
            raise ValueError("Preview-specific parameters on a larger decoder")
        if branch and (branch < 1 or kind != "preview" or depth < 1 or block != "short"):
            raise ValueError("The branch width applies to short residual blocks in Low previews")
        if kernel not in (3, 5) or (direct and fine_depth) or (condition and kind != "window"):
            raise ValueError((kind, kernel, condition, fine_depth))
        if packed and (kind != "preview" or direct or mid_depth or fine_depth):
            raise ValueError("An 8× RGB projection replaces all progressive stages")
        self.source = space.name
        self.stride = space.stride
        self.kind = kind
        self.direct = direct
        self.packed = packed
        self.width = width
        self.middle = middle
        self.fine = fine
        self.condition = condition
        self.tail_margin = 8 * (2 + mid_depth + (fine_depth + 1) // 2) if kind == "preview" else 32
        inputs = space.channels
        packed_channels = inputs * (16 // self.stride) ** 2
        channels = width + 2 * (middle + fine) if condition else width
        self.stem = nn.Sequential(
            nn.Conv2d(
                inputs, channels * (4 if self.stride == 16 else 1), kernel, padding=kernel // 2
            ),
            nn.PixelShuffle(2) if self.stride == 16 else nn.Identity(),
        )
        self.context = Descriptor(space, context, channels)
        self.field = None
        if field_width:
            if kind != "window":
                raise ValueError("A whole-frame feature map requires the windowed renderer")
            self.field = SourceEncoder(
                field_width, channels, field_depth, input_channels=packed_channels
            )
        preview = kind == "preview"
        self.native = None
        if native_depth:
            self.native = nn.Sequential(
                nn.Identity() if self.stride == 16 else nn.PixelUnshuffle(2),
                nn.Conv2d(packed_channels, native_width, 3, padding=1),
                blocks("short", native_depth, native_width),
                nn.SiLU(),
                nn.Conv2d(native_width, 4 * width, 1),
                nn.PixelShuffle(2),
            )
        if preview:
            self.coarse = blocks(block, depth, width, branch)
            self.trunk = (
                nn.SiLU()
                if skip_trunk
                else nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
            )
            self.detail = blocks("short", mid_depth, middle)
            self.fine_blocks = blocks("short", fine_depth, fine)
            alignment = 64 if block == "window" else 16
            radius = (
                self.stride * (kernel // 2)
                + 8 * (3 + depth * (8 if block == "window" else 2) + mid_depth)
                + 4 * fine_depth
            )
            if native_depth:
                radius += 16 * (1 + 2 * native_depth)
            self.footprint = Footprint(
                self.stride, alignment, (radius + alignment - 1) // alignment * alignment
            )
        else:
            self.trunk = blocks(kind, depth, width)
            if kind == "window":
                cells = window_margin([layer.shift for layer in self.trunk], 4)
                self.footprint = Footprint(self.stride, 64, 8 * cells + 64)
            else:
                self.footprint = Footprint.pyramid(self.stride, kind, depth)
        if packed:
            self.head = nn.Sequential(nn.Conv2d(width, 192, 3, padding=1), nn.PixelShuffle(8))
            return
        self.upsample = nn.Sequential(
            nn.Conv2d(width, 4 * middle, 3, padding=1),
            nn.PixelShuffle(2),
            nn.SiLU() if preview else Residual(middle),
        )
        if direct:
            self.head = nn.Sequential(nn.Conv2d(middle, 48, 3, padding=1), nn.PixelShuffle(4))
        else:
            self.upsample.extend(
                [
                    nn.Conv2d(middle, 4 * fine, 3, padding=1),
                    nn.PixelShuffle(2),
                    nn.SiLU() if preview else Residual(fine),
                    nn.Conv2d(fine, 12, 3, padding=1),
                    nn.PixelShuffle(2),
                ]
            )

    def spatial(self, frame: Tensor) -> Tensor | None:
        """Full [B,C,h,w] means to optional stride-16 [B,K,H/16,W/16] context with image-wide statistics."""
        if self.field is None:
            return None
        packed = functional.pixel_unshuffle(frame, 2) if self.stride == 8 else frame
        hidden = self.field.blocks(self.field.input_conv(packed))
        return functional.silu(self.field.upsample_norm(hidden))

    def project(self, codes: Tensor, descriptor: Tensor, field: Tensor | None = None) -> Tensor:
        """[B,C,h,w] codes with [B,2D,1,1] affine and optional /16 map to [B,D,H/8,W/8]."""
        gain, bias = descriptor.chunk(2, 1)
        features = self.stem(codes)
        if self.native is not None:
            features = features + self.native(codes)
        if self.field is not None:
            if field is None:
                raise ValueError("Missing shared spatial context")
            pooled = functional.pixel_shuffle(self.field.upsample(field), 2)
            features = features + self.field.output(pooled)
        return torch.addcmul(bias, features, 1 + gain)

    def features(
        self, codes: Tensor, descriptor: Tensor, field: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """[B,C,h,w] codes, [B,2D,1,1] affine and /16 context to stride-eight hidden and modulation maps."""
        features = self.project(codes, descriptor, field)
        if self.kind == "preview":
            return self.trunk(self.coarse(features)), None
        if not self.condition:
            return self.trunk(features), None
        trunk = features[:, : self.width].contiguous(memory_format=torch.channels_last)
        return self.trunk(trunk), features[:, self.width :]

    def finish(self, hidden: Tensor, modulation: Tensor | None) -> Tensor:
        """Stride-eight [B,D,h,w] maps to signed RGB [B,3,8h,8w] after trimming the coarse halo."""
        if self.packed:
            return self.head(hidden)
        if self.kind == "preview":
            middle = self.detail(self.upsample[2](self.upsample[1](self.upsample[0](hidden))))
            if self.direct:
                return self.head(middle)
            fine = self.fine_blocks(self.upsample[5](self.upsample[4](self.upsample[3](middle))))
            return self.upsample[7](self.upsample[6](fine))
        if modulation is None:
            return self.upsample(hidden)
        low, high = modulation.split((2 * self.middle, 2 * self.fine), 1)
        middle = self.upsample[1](self.upsample[0](hidden))
        middle = self.upsample[2](Pyramid.modulate(middle, low, 2))
        fine = self.upsample[4](self.upsample[3](middle))
        fine = self.upsample[5](Pyramid.modulate(fine, high, 4))
        return self.upsample[7](self.upsample[6](fine))

    def local(self, codes: Tensor, descriptor: Tensor, field: Tensor | None = None) -> Tensor:
        """Aligned [B,C,h,w] code, shared [B,2D,1,1] affine and optional /16 field to signed [B,3,H,W] RGB."""
        return self.finish(*self.features(codes, descriptor, field))

    def decode(
        self,
        codes: Tensor,
        core: int = 0,
        destination: torch.device | str | None = None,
        *,
        host_state: bool = False,
    ) -> Tensor:
        """[B,C,h,w] clean means to [B,3,H,W] unclamped FP32 unit RGB, optionally from CPU tiles."""
        inputs = codes.to(dtype=self.stem[0].weight.dtype, memory_format=torch.channels_last)
        if host_state:
            from stdev.pipelines.taiga.host import conditioning

            descriptor = self.context.tiled(inputs, core // self.stride)
            field = None
            if self.field is not None:
                packed = functional.pixel_unshuffle(inputs, 2) if self.stride == 8 else inputs
                field = conditioning(self.field, packed, core // 16)
                del packed
        else:
            descriptor = self.context(inputs)
            field = self.spatial(inputs)

        def render(local: Tensor, top: int, left: int, bounds: Center) -> Tensor:
            """[B,C,h,w] native region to [B,3,H,W] unclamped FP32 unit RGB for the center."""
            values = local.contiguous(memory_format=torch.channels_last)
            if host_state:
                values = values.to(descriptor.device)
            margin = self.tail_margin
            if self.kind == "window":
                region = None
                if field is not None:
                    height, width = (v * self.stride // 16 for v in local.shape[-2:])
                    y, x = top // 16, left // 16
                    region = field[..., y : y + height, x : x + width].contiguous(
                        memory_format=torch.channels_last
                    )
                    if host_state:
                        region = region.to(descriptor.device)
                projected = self.project(values, descriptor, region)
                modulation = projected[:, self.width :] if self.condition else None
                hidden = window_center(self.trunk, projected[:, : self.width], bounds)
                del projected
            else:
                hidden, modulation = self.features(values, descriptor)
                hidden = bounds.crop(hidden, margin, 8).contiguous(
                    memory_format=torch.channels_last
                )
            if modulation is not None:
                modulation = bounds.crop(modulation, margin, 8).contiguous(
                    memory_format=torch.channels_last
                )
            pixels = self.finish(hidden, modulation)
            return bounds.inside(margin).crop(pixels).float() * 0.5 + 0.5

        if not core:
            output = self.local(inputs, descriptor, field).float() * 0.5 + 0.5
            return output if destination is None else output.to(destination)
        return tiled_centers(inputs, render, self.footprint, core, destination)
