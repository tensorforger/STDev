"""Calculate aligned tile support for local FLUX.2, KVAE and WiT pyramids and verify it on CPU."""

import argparse
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_CACHE_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import model_for


@dataclass(frozen=True)
class Span:
    """Half-open interval of coordinates requested along either spatial axis."""

    start: int
    stop: int

    def partition(self, width: int) -> "Span":
        return Span(self.start // width * width, ((self.stop + width - 1) // width) * width)

    def pixels(self) -> "Span":
        return Span(self.start * 8, self.stop * 8)

    def required(self, conv: nn.Conv2d) -> "Span":
        """Return the input positions needed by the requested convolution outputs."""
        assert conv.dilation == (1, 1) and conv.padding_mode in {"zeros", "replicate", "reflect"}
        width, stride, pad = conv.kernel_size[0], conv.stride[0], conv.padding[0]
        assert (width, stride, pad) == (conv.kernel_size[1], conv.stride[1], conv.padding[1])
        return Span(self.start * stride - pad, (self.stop - 1) * stride - pad + width)

    def normalized(self, layer: nn.Module) -> "Span":
        """Expand requested positions by the radius of a sliding normalization."""
        if type(layer).__name__ == "DecoderSpatialNorm2D":
            layer = layer.norm_layer
        if type(layer).__name__ == "ChannelAffine":
            return self
        assert type(layer).__name__ == "LocalMoments"
        assert isinstance(layer.radius, int) and layer.radius >= 0
        return Span(self.start - layer.radius, self.stop + layer.radius)

    def resnets(self, layers: nn.ModuleList | tuple[nn.Module, ...]) -> "Span":
        value = self
        for layer in reversed(layers):
            assert (
                getattr(layer, "upsample", None) is None
                and getattr(layer, "downsample", None) is None
            )
            shortcut = getattr(layer, "conv_shortcut", getattr(layer, "nin_shortcut", None))
            if shortcut is not None:
                assert value.required(shortcut) == value
            value = value.required(layer.conv2).normalized(layer.norm2)
            value = value.required(layer.conv1).normalized(layer.norm1)
        return value

    def middle(self, block: nn.Module) -> "Span":
        if type(block).__name__ == "MidBlock2D":
            assert list(block._modules) == ["block_1", "attn_1", "block_2"]
            attention = block.attn_1
            assert type(attention).__name__ == "SpatialSelfAttention2D"
            for conv in (attention.q, attention.k, attention.v, attention.proj_out):
                assert self.required(conv) == self
            result = self.resnets((block.block_2,)).partition(attention.window)
            return result.normalized(attention.norm).resnets((block.block_1,))
        assert len(block.resnets) == 2 and len(block.attentions) == 1
        attention = block.attentions[0]
        assert type(attention).__name__ == "WindowAttention"
        if "border" in inspect.getsource(type(attention).forward):
            assert hasattr(attention, "border")
        border = getattr(attention, "border", 0)
        assert isinstance(border, int) and border >= 0
        result = self.resnets(block.resnets[1:])
        windows = result.partition(attention.window)
        context = Span(windows.start - border, windows.stop + border)
        return context.normalized(attention.affine).resnets(block.resnets[:1])


def pyramid_support(span: Span, layer: nn.Module) -> Span:
    """Trace a WiT pyramid backwards through channel mixing, fixed windows and resampling."""
    if isinstance(layer, nn.Sequential):
        for child in reversed(layer):
            span = pyramid_support(span, child)
        return span
    if isinstance(layer, nn.Conv2d):
        return span.required(layer)
    if isinstance(layer, nn.PixelUnshuffle):
        factor = layer.downscale_factor
        return Span(span.start * factor, span.stop * factor)
    if isinstance(layer, nn.PixelShuffle):
        factor = layer.upscale_factor
        return Span(span.start // factor, (span.stop + factor - 1) // factor)
    if isinstance(layer, nn.LayerNorm):
        assert len(layer.normalized_shape) == 1 and type(layer).__name__ == "LocalNorm"
        return span
    if isinstance(layer, nn.SiLU):
        return span
    if type(layer).__name__ == "Residual":
        expanded = pyramid_support(span, layer.branch)
        assert expanded.start <= span.start and expanded.stop >= span.stop
        return expanded
    if type(layer).__name__ == "Window":
        implementation = inspect.getsource(type(layer).forward)
        assert "padded.view(batch, rows, 8, columns, 8, channels)" in implementation
        assert "self.spatial(expanded" in implementation and "roll(" not in implementation
        assert layer.shift in (0, 4)
        assert layer.spatial.stride == (1, 1) and layer.spatial.padding == (1, 1)
        raw = span.required(layer.spatial)
        windows = Span(raw.start + layer.shift, raw.stop + layer.shift).partition(8)
        return Span(windows.start - layer.shift, windows.stop - layer.shift)
    raise ValueError(f"Unknown support for {layer}")


def encoder_span(span: Span, model: nn.Module) -> Span:
    """From a target interval of latent means to the support of the input image."""
    encoder = model.encoder
    if isinstance(encoder, nn.Sequential):
        return pyramid_support(span, encoder)
    if type(model).__name__ == "LocalKVAE":
        value = span.required(encoder.conv_out).normalized(encoder.norm_out).middle(encoder.mid)
        for stage in reversed(encoder.down):
            if hasattr(stage, "downsample"):
                sampler = stage.downsample
                assert type(sampler).__name__ == "PXSDownsample"
                assert sampler.spatial_conv.stride == (2, 2)
                region = value.required(sampler.linear).required(sampler.spatial_conv)
                assert region.start <= value.start * 2 and region.stop >= value.stop * 2
                value = region
            value = value.resnets(stage.block)
        return value.required(encoder.conv_in)
    value = span.required(model.quant_conv).required(encoder.conv_out)
    value = value.normalized(encoder.conv_norm_out).middle(encoder.mid_block)
    for block in reversed(encoder.down_blocks):
        for layer in reversed(block.downsamplers or []):
            if type(layer).__name__ == "EvenDownsample":
                assert layer.conv.padding == (1, 1) and layer.conv.kernel_size == (4, 4)
            else:
                assert layer.padding == 0
            assert layer.conv.stride == (2, 2)
            value = value.required(layer.conv)
        value = value.resnets(block.resnets)
    return value.required(encoder.conv_in)


def decoder_span(span: Span, model: nn.Module) -> Span:
    """From a target interval of RGB pixels to an interval of required latents."""
    decoder = model.decoder
    if isinstance(decoder, nn.Sequential):
        return pyramid_support(span, decoder)
    value = span.required(decoder.conv_out)
    if type(model).__name__ == "LocalKVAE":
        value = value.normalized(decoder.norm_out)
        for layer in decoder.modules():
            if type(layer).__name__ == "DecoderSpatialNorm2D":
                assert span.required(layer.conv_y) == span.required(layer.conv_b) == span
                source = inspect.getsource(type(layer).forward)
                assert 'mode="nearest"' in source or (
                    "rows, vertical, cols, horizontal" in source
                    and source.count("[:, :, :, None, :, None]") == 2
                )
        for stage in decoder.up:
            if hasattr(stage, "upsample"):
                sampler = stage.upsample
                assert type(sampler).__name__ == "PXSUpsample"
                region = value.required(sampler.linear).required(sampler.spatial_conv)
                assert region.start <= value.start and region.stop >= value.stop
                value = Span(region.start // 2, (region.stop + 1) // 2)
            value = value.resnets(stage.block)
        return value.middle(decoder.mid).required(decoder.conv_in)
    value = value.normalized(decoder.conv_norm_out)
    latent_inputs = []
    for stage in reversed(range(len(decoder.up_blocks))):
        block = decoder.up_blocks[stage]
        for layer in reversed(block.upsamplers or []):
            if type(layer).__name__ == "EvenUpsample":
                assert isinstance(layer.conv, nn.ConvTranspose2d)
                assert layer.conv.stride == (2, 2) and layer.conv.kernel_size == (4, 4)
                assert layer.conv.dilation == layer.conv.padding == (1, 1)
                assert layer.conv.output_padding == (0, 0)
                value = Span((value.start - 1) // 2, value.stop // 2 + 1)
            elif type(layer).__name__ == "SubpixelUpsample":
                assert layer.conv.out_channels == 4 * layer.conv.in_channels
                assert "pixel_shuffle" in inspect.getsource(type(layer).forward)
                value = Span(value.start // 2, (value.stop + 1) // 2).required(layer.conv)
            else:
                assert layer.interpolate and not layer.use_conv_transpose
                value = value.required(layer.conv)
                value = Span(value.start // 2, (value.stop + 1) // 2)
        value = value.resnets(block.resnets)
        for layer in block.resnets:
            if type(layer).__name__ == "ConditionedResidual":
                factor = 2**stage
                for route in (layer.first, layer.second):
                    assert route.interpolation in {"nearest", "bilinear"}
                    border = int(route.interpolation == "bilinear" and factor > 1)
                    sites = Span(
                        value.start // factor - border, (value.stop - 1) // factor + 1 + border
                    )
                    latent_inputs.append(sites.required(route.projection))
    main = value.middle(decoder.mid_block).required(decoder.conv_in).required(model.post_quant_conv)
    return Span(
        min(x.start for x in [main, *latent_inputs]), max(x.stop for x in [main, *latent_inputs])
    )


def difference(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    """[1,C,H,W] fp32 tensors of raw latents or RGB in [0,1] to error statistics."""
    delta = (actual.double() - expected.double()).abs()
    return dict(maximum=float(delta.max()), rms=float(delta.square().mean().sqrt()))


@torch.inference_mode()
def audit(name: str, verify: bool) -> dict:
    model = model_for(name, "cpu")
    assert type(model).__name__ in {"LocalFlux", "LocalKVAE", "Pyramid", "Hybrid"}
    assert not any(
        isinstance(layer, (nn.GroupNorm, nn.BatchNorm2d, nn.InstanceNorm2d))
        for layer in model.modules()
    )
    if type(model).__name__ == "Hybrid":
        streams = (model.encoder, model.decoder)
        assert sum(isinstance(layer, nn.Sequential) for layer in streams) == 1
        attentions = tuple(
            None if isinstance(layer, nn.Sequential) else layer.mid_block.attentions[0]
            for layer in streams
        )
        for side, attention in zip(streams, attentions, strict=True):
            if attention is None:
                assert any(type(child).__name__ == "Window" for child in side.modules())
            else:
                assert attention.window == 8
        width = 8
    elif type(model).__name__ == "Pyramid":
        assert list(model._modules) == ["encoder", "decoder"]
        assert "mean, offset = self.encoder(image).float().chunk(2" in inspect.getsource(
            type(model).posterior
        )
        assert "return self.decoder(latents)" in inspect.getsource(type(model).reconstruct)
        assert all(
            any(type(child).__name__ == "Window" for child in side.modules())
            for side in (model.encoder, model.decoder)
        )
        attentions = (None, None)
        width = 8
    else:
        if type(model).__name__ == "LocalKVAE":
            attentions = (model.encoder.mid.attn_1, model.decoder.mid.attn_1)
        else:
            attentions = (
                model.encoder.mid_block.attentions[0],
                model.decoder.mid_block.attentions[0],
            )
        width = attentions[0].window
        assert width == attentions[1].window
    stride = 8 * width
    center = Span(48, 80)
    area = center.pixels()
    assert area.start % stride == area.stop % stride == 0
    encoder = encoder_span(center, model)
    decoder = decoder_span(area, model)
    total = encoder_span(decoder, model)
    report = dict(window=width, core=[area.start, area.stop])
    for stage, attention in zip(("encoder", "decoder"), attentions, strict=True):
        if hasattr(attention, "border"):
            report[f"{stage}_border"] = attention.border
    for key, source in (("encode", encoder), ("decode", decoder.pixels()), ("together", total)):
        aligned = source.partition(stride)
        report[key] = dict(
            left=area.start - source.start,
            right=source.stop - area.stop,
            aligned_pad=max(area.start - aligned.start, aligned.stop - area.stop),
        )
    if verify:
        data = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")
        rgb = torch.from_numpy(data[350:351].copy()).permute(0, 3, 1, 2).float() / 255

        def encode(x: torch.Tensor) -> torch.Tensor:
            """[1,3,H,W] RGB in [0,1] to raw means [1,32,H/8,W/8]."""
            return model.posterior(x * 2 - 1)[0]

        def decode(z: torch.Tensor) -> torch.Tensor:
            """[1,32,h,w] raw means to clipped [1,3,8h,8w] RGB in [0,1]."""
            return (model.reconstruct(z) * 0.5 + 0.5).clamp(0, 1)

        means = encode(rgb)
        full = decode(means)
        for key in ("encode", "decode", "together"):
            margin = area.start - report[key]["aligned_pad"]
            if key == "together" and margin <= 0:
                pad = stride - margin
                larger = nn.functional.pad(rgb, (pad,) * 4, mode="reflect")
                combined = decode(encode(larger))
                core = slice(area.start + pad, area.stop + pad)
                target = combined[..., core, core]
                if margin < 0:
                    tile = larger[..., stride:-stride, stride:-stride]
                    local = decode(encode(tile))
                    core = slice(area.start - margin, area.stop - margin)
                    actual = local[..., core, core]
                else:
                    actual = full[..., 384:640, 384:640]
                report[key]["fp32"] = difference(actual, target)
                report[key]["reference_side"] = int(larger.shape[-1])
                continue
            assert 0 < margin < area.start
            if key == "decode":
                tile = means[..., margin // 8 : -margin // 8, margin // 8 : -margin // 8]
            else:
                tile = encode(
                    rgb[..., margin:-margin, margin:-margin].contiguous(
                        memory_format=torch.channels_last
                    )
                )
            if key == "encode":
                target = means[..., 48:80, 48:80]
                offset = (area.start - margin) // 8
            else:
                target = full[..., 384:640, 384:640]
                offset = area.start - margin
                tile = decode(tile.contiguous(memory_format=torch.channels_last))
            result = difference(
                tile[..., offset : offset + target.shape[-1], offset : offset + target.shape[-1]],
                target,
            )
            report[key]["fp32"] = result
    print(name, report, flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    base = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "support"
    base.mkdir(exist_ok=True, parents=True)
    for name in args.models:
        report = audit(name, args.verify)
        suffix = "_fp32" if args.verify else ""
        (base / f"{name}{suffix}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
