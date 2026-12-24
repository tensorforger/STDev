"""One-call native decoder with fixed conditioning and a local Ay RGB readout."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.flux2.model import ModelConfig, SourceEncoder, TransformerBlock
from stdev.pipelines.taiga.direct import SPACES, LatentSpace
from stdev.pipelines.taiga.partial import run_block
from stdev.pipelines.taiga.readout import readout
from stdev.pipelines.taiga.tiles import window_margin
from stdev.pipelines.vae.decoder import ARCHITECTURES, Pyramid
from stdev.pipelines.vae.model import LocalKVAE


def frame_statistics(frame: Tensor) -> Tensor:
    """Summarize [B,C,H,W] normalized latents as [B,3C] FP32 means, standard deviations and detail RMS."""
    x = frame.float()
    average = x.mean((2, 3))
    std = x.std((2, 3), correction=0)
    h, w = x.shape[-2:]
    extended = functional.pad(x, (0, w % 2, 0, h % 2), mode="replicate") if (h % 2 or w % 2) else x
    smooth = functional.interpolate(
        functional.avg_pool2d(extended, 2), scale_factor=2, mode="nearest"
    )
    details = x - smooth[:, :, :h, :w]
    return torch.cat([average, std, details.square().mean((2, 3)).sqrt()], 1)


class FixedBlock(TransformerBlock):
    """A shifted transformer whose two affine transforms and residual gates are folded at export."""

    def __init__(self, config: ModelConfig, shift: bool) -> None:
        super().__init__(config, shift)
        del self.modulation, self.norm
        self.first = nn.LayerNorm(config.width, eps=1e-6)
        self.second = nn.LayerNorm(config.width, eps=1e-6)

    def forward(self, tokens: Tensor) -> Tensor:
        """Spatial tokens [B,H,W,D] to the same shape. H and W are positive multiples of eight."""
        tokens = tokens + self._attention(self.first(tokens))
        return tokens + self._feed_forward(self.second(tokens))


def run_group(
    hidden: Tensor, blocks: Sequence[nn.Module], condition: Tensor | None = None
) -> Tensor:
    """Run window blocks on [B,H,W,D] at stride eight with an optional [B,K] shared condition."""
    for block in blocks:
        hidden = run_block(block, hidden, condition)
    return hidden


def tiled_group(
    hidden: Tensor,
    blocks: Sequence[TransformerBlock],
    core: int,
    condition: Tensor | None = None,
) -> Tensor:
    """Tile [B,H,W,D] stride-eight tokens using the same optional [B,K] condition at all centers."""
    margin = window_margin([block.shift for block in blocks])
    height, width = hidden.shape[1:3]
    extent = core // 8
    if extent >= max(height, width):
        return run_group(hidden, blocks, condition)
    output = torch.empty_like(hidden)
    for row in range(0, height, extent):
        top, bottom = max(row - margin, 0), min(row + extent, height)
        for column in range(0, width, extent):
            left, right = max(column - margin, 0), min(column + extent, width)
            tile = hidden[:, top : bottom + margin, left : right + margin].contiguous()
            result = run_group(tile, blocks, condition)
            output[:, row:bottom, column:right] = result[
                :, row - top : bottom - top, column - left : right - left
            ]
            del result, tile
    return output


class Bridge(nn.Module):
    """Share global normalization, perform fixed-window synthesis, then render the local code in RGB."""

    def __init__(
        self,
        source: str | LatentSpace,
        readout: str = "medium",
        depth: int = 16,
        width: int = 576,
        hidden: int = 2304,
        context: int = 320,
        context_depth: int = 2,
        noise: float = 1.0,
        extra_channels: int = 0,
        native_skip: bool = False,
        frame_affine: bool = False,
    ) -> None:
        super().__init__()
        space = SPACES.get(source) if isinstance(source, str) else source
        if not isinstance(space, LatentSpace) or readout not in ("medium", "high"):
            raise ValueError((source, readout))
        if space.name in SPACES and SPACES[space.name] != space:
            raise ValueError(f"Incorrect geometry for {space.name}")
        if depth < 1 or depth % 2 or width % 64 or noise < 0:
            raise ValueError((depth, width, noise))
        if extra_channels < 0 or (readout != "medium" and (extra_channels or native_skip)):
            raise ValueError("Additional features require a compatible WiT readout")
        self.source = space.name
        self.readout = readout
        self.stride = space.stride
        self.noise = noise
        self.extra_channels = extra_channels
        self.native_skip = native_skip
        self.register_buffer("temperature", torch.tensor(float(noise)), persistent=False)
        self.register_buffer("std", torch.ones(1, 32, 1, 1))
        self.register_buffer("center", torch.zeros(1, 32, 1, 1))
        self.register_buffer("scale", torch.ones(1, 32, 1, 1))
        self.align = nn.Conv2d(space.channels, 32 * (space.stride // 8) ** 2, 3, padding=1)
        self.context = SourceEncoder(
            context, width, context_depth, input_channels=space.channels * (16 // space.stride) ** 2
        )
        self.start = nn.Conv2d(64, width, 3, padding=1)
        config = ModelConfig(width=width, depth=depth, mlp_hidden=hidden)
        self.blocks = nn.ModuleList(FixedBlock(config, i % 2 == 1) for i in range(depth))
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.end = nn.Linear(width, 32 + extra_channels)
        if readout == "medium":
            channels = 32 + extra_channels + (self.align.in_channels if native_skip else 0)
            self.rgb = Pyramid(ARCHITECTURES["wit"], inputs=channels, outputs=3)
        else:
            self.rgb = LocalKVAE().decoder

        self.frame_affine = nn.Linear(3 * space.channels, 64) if frame_affine else None
        if self.frame_affine is not None:
            nn.init.zeros_(self.frame_affine.weight)
            nn.init.zeros_(self.frame_affine.bias)

    def correct_base(self, aligned: Tensor, frame: Tensor) -> Tensor:
        """Apply one global per-channel gain and bias consistently across the entire frame.

        args:
            aligned: [B,32,h/8,w/8] standardized prediction for a crop or full frame
            frame: [B,C,H/s,W/s] full normalized means, possibly on the host
        returns:
            calibrated: [B,32,h/8,w/8] in the same latent coordinates and dtype
        """
        if self.frame_affine is None:
            return aligned
        summary = frame_statistics(frame)
        terms = self.frame_affine(summary.to(self.frame_affine.weight)).to(
            device=aligned.device, dtype=torch.float32
        )
        gain, bias = terms[:, :, None, None].chunk(2, 1)
        return (aligned.float() * (1 + gain) + bias).to(aligned.dtype)

    def condition(self, frame: Tensor) -> Tensor:
        """Normalized [B,C,H/s,W/s] means at native stride s to shared [B,G,H/16,W/16]."""
        packed = functional.pixel_unshuffle(frame, 2) if self.stride == 8 else frame
        hidden = self.context.blocks(self.context.input_conv(packed))
        return functional.silu(self.context.upsample_norm(hidden))

    def noise_for(self, codes: Tensor) -> Tensor:
        """Normalized [B,C,h,w] means to the full fixed-scale FP32 noise [B,32,H/8,W/8]."""
        factor = self.stride // 8
        shape = (len(codes), 32, codes.shape[-2] * factor, codes.shape[-1] * factor)
        if not self.noise:
            return torch.zeros(shape, device=codes.device, dtype=torch.float32)
        return torch.randn(shape, device=codes.device, dtype=torch.float32) * self.temperature

    def readout_inputs(
        self, codes: Tensor, aligned: Tensor, noise: Tensor, output: Tensor
    ) -> Tensor:
        """Form the raw 32-channel readout and append optional features without perturbing its scale.

        args:
            codes: normalized native [B,C,H/s,W/s] means
            aligned: standardized [B,32,H/8,W/8] prediction from the affine map
            noise: pre-scaled FP32 field matching aligned
            output: [B,32+D,H/8,W/8] velocity followed by D learned features
        returns:
            raw: [B,32+D+K,H/8,W/8] in model dtype, K is C with a native skip and zero otherwise
        """
        delta = noise - output[:, :32].float()
        result = aligned.float() + delta * self.std.to(delta)
        raw = (result * self.scale.to(result) + self.center.to(result)).to(codes.dtype)
        if not self.extra_channels and not self.native_skip:
            return raw
        features = [raw]
        if self.extra_channels:
            features.append(output[:, 32:].to(codes.dtype))
        if self.native_skip:
            native = (
                functional.interpolate(codes, scale_factor=2, mode="nearest")
                if self.stride == 16
                else codes
            )
            features.append(native)
        return torch.cat(features, dim=1)

    def project(
        self,
        codes: Tensor,
        grid: Tensor,
        noise: Tensor,
        core: int = 0,
        group: int = 4,
        frame: Tensor | None = None,
    ) -> Tensor:
        """Local NCHW codes, stride-16 grid, stride-8 noise and optional full codes to [B,D,H/8,W/8]."""
        aligned = self.align(codes)
        if self.stride == 16:
            aligned = functional.pixel_shuffle(aligned, 2)
        if self.frame_affine is not None:
            aligned = self.correct_base(aligned, codes if frame is None else frame)
        if aligned.shape != noise.shape:
            raise ValueError((aligned.shape, noise.shape))
        coarse = self.context.upsample(grid)
        guidance = self.context.output(functional.pixel_shuffle(coarse, 2))
        inputs = torch.cat((noise.to(aligned.dtype), aligned), 1)
        tokens = guidance + self.start(inputs.contiguous(memory_format=torch.channels_last))
        del coarse, guidance, inputs
        height, width = tokens.shape[-2:]
        if (height % 8 or width % 8) and not getattr(self, "mask_partial", False):
            tokens = functional.pad(tokens, (0, (-width) % 8, 0, (-height) % 8), mode="replicate")
        tokens = tokens.permute(0, 2, 3, 1).contiguous()
        if core:
            if core < 64 or core % 64 or group < 2 or group % 2:
                raise ValueError("Use a positive 64-pixel multiple and an even number of blocks")
            for i in range(0, len(self.blocks), group):
                tokens = tiled_group(tokens, self.blocks[i : i + group], core)
        else:
            tokens = run_group(tokens, self.blocks)
        output = self.end(self.norm(tokens[:, :height, :width])).permute(0, 3, 1, 2)
        return self.readout_inputs(codes, aligned, noise, output)

    def predict(self, codes: Tensor, grid: Tensor, noise: Tensor) -> Tensor:
        """Normalized means, shared NCHW context and Gaussian input to [B,3,H,W] unclipped signed RGB."""
        raw = self.project(codes, grid, noise)
        return self.rgb(raw.contiguous(memory_format=torch.channels_last))

    def forward(self, codes: Tensor) -> Tensor:
        """Clean [B,C,h,w] means to signed [B,3,H,W] with one draw of internal texture noise."""
        return self.predict(codes, self.condition(codes), self.noise_for(codes))

    def decode(
        self,
        codes: Tensor,
        core: int = 0,
        destination: torch.device | str | None = None,
        noise: Tensor | None = None,
        group: int = 4,
    ) -> Tensor:
        """Render one complete image or overlapping feature tiles.

        args:
            codes: native means [B,24,h,w] at stride 16 or [B,32,h,w] at stride 8
            core: tile center extent in pixels, a multiple of 64. Use zero for full decoding
            destination: optional CPU or CUDA device for assembled RGB
            noise: optional fixed FP32 draw [B,32,H/8,W/8] including the desired temperature
            group: number of consecutive transformer blocks to tile together
        returns:
            pixels: FP32 [B,3,H,W] in nominal unit range, unclamped
        """
        codes = codes.to(dtype=self.align.weight.dtype, memory_format=torch.channels_last)
        if noise is None:
            noise = self.noise_for(codes)
        grid = self.condition(codes)
        raw = self.project(codes, grid, noise, core, group)
        del noise, grid

        return readout(self.rgb, raw, core, destination)
