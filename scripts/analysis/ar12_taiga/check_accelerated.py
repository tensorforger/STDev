"""Test fused projections against the unfused operators in FP32."""

import sys

import torch
from torch.nn import functional

from stdev.pipelines.flux2.model import ModelConfig, TransformerBlock
from stdev.pipelines.taiga.accelerated import ActivatedNorm, FusedWindow, specialize_windows
from stdev.pipelines.taiga.bridge import FixedBlock
from stdev.pipelines.taiga.direct import Direct
from stdev.pipelines.taiga.fused_flow import (
    InferenceBlock,
    Spatial,
    frozen_copy,
    modulate,
    transposed,
)
from stdev.pipelines.taiga.fused_preview import FusedPreview
from stdev.pipelines.vae.decoder import TEST_ARCHITECTURE, LocalNorm, Pyramid, Window
from stdev.pipelines.vae.model import ChannelAffine, DecoderSpatialNorm2D, PXSUpsample


@torch.inference_mode()
def check(device: str = "cpu") -> None:
    """Run synthetic FP32 equivalence checks on non-square arrays and shifted window seams."""
    torch.manual_seed(1234)
    torch.set_num_threads(4)
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    for channels in (32, 64):
        layer = PXSUpsample(channels).to(device)
        layer.spatial_conv.padding_mode = "zeros"
        optimized = transposed(layer)
        for h, w in ((1, 1), (2, 3), (13, 10)):
            x = torch.randn(2, channels, h, w, device=device).contiguous(
                memory_format=torch.channels_last
            )
            a = layer(x)
            b = optimized(x)
            torch.testing.assert_close(a, b, rtol=2e-5, atol=3e-6)
            print("up", tuple(x.shape), (a - b).abs().max().item())
    normal = DecoderSpatialNorm2D(32, 16)
    normal.norm_layer = ChannelAffine(normal.norm_layer, None)
    normal.norm_layer.weight.normal_()
    normal.norm_layer.bias.normal_()
    normal.to(device)
    fused = Spatial(normal)
    codes = torch.randn(2, 16, 3, 5, device=device)
    for scale in (1, 2, 4, 8):
        x = torch.randn(2, 32, 3 * scale, 5 * scale, device=device)
        a = functional.silu(normal(x, codes))
        b = fused(x, codes)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-6)
        print("spatial", scale, (a - b).abs().max().item())
    for width in (64, 576, 1152):
        x = torch.randn(2, 4, 8, width, device=device)
        mask = torch.randn(2, 6 * width, device=device)
        for part in (0, 3):
            a, b = mask[:, None, None].chunk(6, dim=-1)[part : part + 2]
            reference = functional.layer_norm(x, (width,), eps=1.0e-6) * (1 + b) + a
            test = modulate(x, mask, part)
            print("norm", width, part, (test - reference).abs().max().item())
            torch.testing.assert_close(test, reference, rtol=1e-5, atol=5e-6)
    for cls in (TransformerBlock, FixedBlock):
        for shift in (False, True):
            model = cls(ModelConfig(width=128, mlp_hidden=256), shift).to(device)
            model.relative_bias.normal_()
            model.key_norm.weight.normal_()
            model.query_norm.weight.normal_()
            fused = InferenceBlock(model, True, True)
            for h, w in ((8, 8), (16, 24)):
                x = torch.randn(2, h, w, 128, device=device)
                for a, b in (
                    (model._attention(x), fused.attend(x)),
                    (model._feed_forward(x), fused.feed_forward(x)),
                ):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-6)
                    print("block", cls.__name__, shift, h, w, (a - b).abs().max().item())
    for channels in (16, 48, 192, 224):
        normal = LocalNorm(channels, device=device)
        normal.weight.normal_()
        normal.bias.normal_()
        for h, w in ((3, 5), (8, 12)):
            x = torch.randn(1, channels, h, w, device=device)
            reference = functional.silu(normal(x))
            result = ActivatedNorm(normal)(x)
            torch.testing.assert_close(reference, result, rtol=1e-5, atol=3e-6)
    for shift in (0, 4):
        layer = Window(128, shift).to(device)
        for h, w in ((1, 1), (8, 8), (9, 15), (16, 24)):
            x = torch.randn(2, 128, h, w, device=device)
            a, b = layer(x), FusedWindow(layer)(x)
            print("window", shift, h, w, (a - b).abs().max().item())
            torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-6)
    pyramid = Pyramid(TEST_ARCHITECTURE, inputs=48, outputs=3).to(
        device=device, memory_format=torch.channels_last
    )
    pyramid.condition.weight.normal_(std=0.1)
    sample = torch.randn(2, 48, 8, 12, device=device).contiguous(memory_format=torch.channels_last)
    truth = pyramid(sample)
    specialize_windows(pyramid)
    torch.testing.assert_close(truth, pyramid(sample), rtol=1e-5, atol=3e-6)
    for source in ("h3", "flux"):
        for kind, condition in (("window", False), ("window", True), ("conv", False)):
            model = (
                Direct(source, kind, width=64, depth=2, middle=32, fine=16, condition=condition)
                .eval()
                .requires_grad_(False)
                .to(device=device, memory_format=torch.channels_last)
            )
            example = torch.randn(
                2, model.stem[0].in_channels, 64 // model.stride, 96 // model.stride, device=device
            )
            trained = frozen_copy(model)
            specialize_windows(trained)
            output = trained.decode(example)
            expected = model.decode(example)
            print("unified", source, kind, condition, (output - expected).abs().max().item())
            torch.testing.assert_close(output, expected, rtol=1e-5, atol=3e-6)
            torch.testing.assert_close(trained.decode(example, 64), expected, rtol=1e-5, atol=3e-6)
    for source in ("h3", "flux"):
        for options in (
            dict(depth=0, packed=True, skip_trunk=True),
            dict(depth=1, direct=True, kernel=5),
            dict(depth=2, native_width=32, native_depth=2, mid_depth=1),
        ):
            model = (
                Direct(source, "preview", width=32, middle=32, fine=16, **options)
                .eval()
                .requires_grad_(False)
                .to(device)
                .to(memory_format=torch.channels_last)
            )
            sample = torch.randn(
                2, model.stem[0].in_channels, 64 // model.stride, 96 // model.stride, device=device
            )
            truth = model.decode(sample)
            for all_layers in (True, False):
                fused = FusedPreview(model, all_layers)
                result = fused(sample)
                print(source, options, all_layers, (result - truth).abs().max().item(), flush=True)
                torch.testing.assert_close(result, truth, atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(fused.decode(sample, 64), truth, atol=2e-6, rtol=1e-5)
            wide = torch.randn(
                1, model.stem[0].in_channels, 48 // model.stride, 400 // model.stride, device=device
            )
            reference = model.decode(wide)
            actual = FusedPreview(model).decode(wide, 128)
            torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)


if __name__ == "__main__":
    check(*sys.argv[1:])
