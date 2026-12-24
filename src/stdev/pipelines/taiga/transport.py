"""Decoder with conditional flow in the internal RGB representation and shared frame context."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.ayvae.translator import Translator
from stdev.pipelines.flux2.model import ModelConfig, shift_sigmas
from stdev.pipelines.taiga.bridge import run_group, tiled_group
from stdev.pipelines.taiga.direct import SPACES, LatentSpace
from stdev.pipelines.taiga.readout import readout
from stdev.pipelines.vae.decoder import ARCHITECTURES, Pyramid
from stdev.pipelines.vae.model import Decoder2D, DecoderSpatialNorm2D, LocalKVAE


def add_readout_channels(decoder: Decoder2D, channels: int) -> None:
    """Expand the RGB stem and all spatial affine inputs, preserving their 3×3 or 1×1 support."""
    names = ["conv_in"]
    for name, module in decoder.named_modules():
        if isinstance(module, DecoderSpatialNorm2D):
            names.extend([f"{name}.conv_y", f"{name}.conv_b"])
    for name in names:
        layer = decoder.get_submodule(name)
        if layer.in_channels != 32 or layer.groups != 1 or layer.padding_mode != "zeros":
            raise ValueError(f"Unexpected RGB projection {name}")
        projected = nn.Conv2d(
            32 + channels, layer.out_channels, layer.kernel_size, padding=layer.padding
        )
        decoder.set_submodule(name, projected)


class Transport(nn.Module):
    """Predict color-conditioned texture in normalized residual coordinates before local rendering."""

    def __init__(
        self,
        source: str | LatentSpace,
        readout: str = "high",
        depth: int = 16,
        width: int = 576,
        hidden: int = 2304,
        context: int = 320,
        context_depth: int = 2,
        condition_width: int = 512,
        calls: int = 4,
        noise: float = 1.0,
        shift: float = 1.25,
        correction: float = 0.55,
        native_skip: bool = False,
    ) -> None:
        super().__init__()
        space = SPACES.get(source) if isinstance(source, str) else source
        if not isinstance(space, LatentSpace) or readout not in ("medium", "high"):
            raise ValueError((source, readout))
        if space.name in SPACES and SPACES[space.name] != space:
            raise ValueError(f"Incorrect geometry for {space.name}")
        if depth <= 0 or width % 64 or calls < 1 or noise < 0 or shift <= 0:
            raise ValueError((depth, width, calls, noise, shift))
        self.source = space.name
        self.readout = readout
        self.stride = space.stride
        self.calls = calls
        self.noise = noise
        self.shift = shift
        self.correction = correction
        self.native_skip = native_skip
        config = ModelConfig(
            width=width,
            depth=depth,
            mlp_hidden=hidden,
            source_encoder_width=context,
            source_encoder_blocks=context_depth,
            condition_dim=condition_width,
        )
        packed = space.channels * (16 // self.stride) ** 2
        self.predictor = Translator(
            config, False, None if packed == 128 and self.stride == 8 else packed
        )
        self.align = nn.Conv2d(space.channels, 32 * (self.stride // 8) ** 2, 3, padding=1)
        self.register_buffer("std", torch.ones(1, 32, 1, 1))
        self.register_buffer("center", torch.zeros(1, 32, 1, 1))
        self.register_buffer("scale", torch.ones(1, 32, 1, 1))
        if readout == "medium":
            channels = 32 + (space.channels if native_skip else 0)
            self.rgb = Pyramid(ARCHITECTURES["wit"], inputs=channels, outputs=3)
        else:
            self.rgb = LocalKVAE().decoder
            if self.native_skip:
                add_readout_channels(self.rgb, self.align.in_channels)

    def readout_inputs(self, codes: Tensor, raw: Tensor) -> Tensor:
        """Native [B,C,H/s,W/s] means and sampled [B,32,H/8,W/8] to [B,32+K,H/8,W/8].

        The initial 32 channels stay in raw Ay coordinates. K is either zero or the
        native channel count, with H3 codes repeated on the finer grid.
        """
        raw = raw.to(dtype=codes.dtype, memory_format=torch.channels_last)
        if not self.native_skip:
            return raw
        native = (
            functional.interpolate(codes, scale_factor=2, mode="nearest")
            if self.stride == 16
            else codes
        )
        return torch.cat((raw, native), 1).contiguous(memory_format=torch.channels_last)

    def base(self, codes: Tensor) -> Tensor:
        """Native means [B,C,h,w] to standardized RGB baseline [B,32,H/8,W/8]."""
        result = self.align(codes)
        return functional.pixel_shuffle(result, 2) if self.stride == 16 else result

    def context(self, frame: Tensor) -> Tensor:
        """Clean native means [B,C,h,w] to normalized context [B,K,H/16,W/16] for the full frame."""
        packed = functional.pixel_unshuffle(frame, 2) if self.stride == 8 else frame
        module = self.predictor.source_encoder
        hidden = module.blocks(module.input_conv(packed))
        return functional.silu(module.upsample_norm(hidden))

    def guidance(self, grid: Tensor) -> Tensor:
        """Stride-16 frame features [B,K,h,w] to [B,D,2h,2w] shared by every flow step."""
        module = self.predictor.source_encoder
        return module.output(functional.pixel_shuffle(module.upsample(grid), 2))

    def velocity(
        self,
        residual: Tensor,
        time: Tensor,
        base: Tensor,
        shared: Tensor,
        core: int = 0,
        group: int = 4,
    ) -> Tensor:
        """Predict conditional velocity with shared source features.

        args:
            residual: current normalized state [B,32,h,w]
            time: noise fraction [B] in [0,1]
            base: aligned standardized code [B,32,h,w]
            shared: frame context [B,D,h,w]
            core: tile center width in output pixels, zero for a single pass
            group: transformer blocks per group
        returns:
            velocity: [B,32,h,w] FP32
        """
        model = self.predictor
        empty = torch.zeros_like(time)
        condition = model.conditioning(time, empty, empty.bool())
        values = torch.cat((residual.to(base.dtype), base), dim=1).contiguous(
            memory_format=torch.channels_last
        )
        hidden = model.input_conv(values) + shared
        height, width = hidden.shape[-2:]
        if (height % 8 or width % 8) and not getattr(self, "mask_partial", False):
            hidden = functional.pad(hidden, (0, (-width) % 8, 0, (-height) % 8), mode="replicate")
        tokens = hidden.movedim(1, -1).contiguous()
        if core:
            if core < 64 or core % 64 or group < 1:
                raise ValueError((core, group))
            for index in range(0, len(model.blocks), group):
                tokens = tiled_group(tokens, model.blocks[index : index + group], core, condition)
        else:
            tokens = run_group(tokens, model.blocks, condition)
        offset, scale = model.output_modulation(condition)[:, None, None].chunk(2, -1)
        tokens = model.output_norm(tokens[:, :height, :width]) * (1 + scale) + offset
        return model.output(tokens).movedim(-1, 1).float()

    def sample(
        self,
        base: Tensor,
        shared: Tensor,
        noise: Tensor,
        core: int = 0,
        group: int = 4,
        gradient_calls: int | None = None,
        predict: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> Tensor:
        """Standardized [B,32,h,w] base and noise, [B,D,h,w] context to raw FP32 [B,32,h,w] means.

        For RGB fine-tuning retain gradients only through the indicated number of final calls.
        An optional tiled predictor accepts the state and times [B] and returns the same-shaped velocity.
        """
        if noise.shape != base.shape:
            raise ValueError((base.shape, noise.shape))
        if gradient_calls is not None and not 0 <= gradient_calls <= self.calls:
            raise ValueError(gradient_calls)
        times = shift_sigmas(
            torch.linspace(1, 0, self.calls + 1, device=base.device, dtype=torch.float32),
            self.shift,
        )
        state = noise.float()
        previous = None
        interval = 1.0
        for index, (time, delta) in enumerate(zip(times[:-1], times.diff(), strict=True)):
            retain = gradient_calls is None or index >= self.calls - gradient_calls
            with torch.set_grad_enabled(retain and torch.is_grad_enabled()):
                times_for_batch = time.expand(len(state))
                if predict is None:
                    velocity = self.velocity(state, times_for_batch, base, shared, core, group)
                else:
                    velocity = predict(state, times_for_batch)
            update = (
                velocity
                if previous is None
                else velocity + self.correction * (delta / interval) * (velocity - previous)
            )
            state = state + delta * update
            previous, interval = velocity, delta
        return (base.float() + self.std.to(state) * state) * self.scale.to(state) + self.center.to(
            state
        )

    def decode(
        self,
        codes: Tensor,
        core: int = 0,
        destination: torch.device | str | None = None,
        noise: Tensor | None = None,
        group: int = 4,
    ) -> Tensor:
        """Render normalized full-frame means to RGB in one or more spatial tiles.

        args:
            codes: normalized [B,C,H/s,W/s] means in the chosen space, H and W divisible by 16
            core: center extent in pixels, a multiple of 64 or zero for a single pass
            destination: optional device for the assembled RGB image
            noise: optional fixed [B,32,H/8,W/8] normalized noise including the desired scale
            group: transformer blocks per tile
        returns:
            pixels: [B,3,H,W] unclipped unit RGB in FP32
        """
        codes = codes.to(dtype=self.align.weight.dtype, memory_format=torch.channels_last)
        base = self.base(codes)
        shared = self.guidance(self.context(codes))
        if noise is None:
            noise = (
                torch.randn(base.shape, device=base.device, dtype=torch.float32) * self.noise
                if self.noise
                else torch.zeros_like(base, dtype=torch.float32)
            )
        raw = self.readout_inputs(codes, self.sample(base, shared, noise, core, group))
        del shared, base, noise

        return readout(self.rgb, raw, core, destination)
