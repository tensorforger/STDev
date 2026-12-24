"""Compare prospective fused low-resolution preview layers on exactly the same native training data."""

import argparse
import copy
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.fused_context import ContextPreview
from stdev.pipelines.taiga.fused_preview import FusedPreview, Projection
from stdev.pipelines.taiga.fused_rgb import Configuration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_narrow import PHASE, inputs, label, load_run, measure
from feature_projection import Feature, project

CASES = (
    (174, "stem"),
    (175, "stem"),
    (174, "trunk"),
    (175, "trunk"),
    (174, "first"),
    (174, "second"),
    (178, "first"),
    (178, "second"),
)


def geometries(layer: Projection) -> Iterator[Configuration]:
    """Select tiles for powers of two and the native 24 channels."""
    for width in (32, 64):
        if width > max(32, layer.weight.shape[1]):
            continue
        for r, c, s, w in (
            (64, 64, 3, 2),
            (64, 64, 3, 4),
            (128, 64, 3, 4),
            (128, 64, 4, 4),
            (128, 128, 2, 4),
            (64, 128, 3, 4),
            (128, 32, 3, 2),
            (128, 32, 4, 2),
            (64, 32, 3, 2),
            (256, 32, 3, 4),
            (128, 64, 2, 2),
        ):
            if c <= layer.weight.shape[0]:
                yield Configuration(r, c, width, s, w, False)


def candidates(model: FusedPreview, key: str) -> list[str]:
    if key in ("stem", "trunk"):
        return [key]
    return [f"coarse.{i}.{key}" for i in range(len(model.coarse))]


def build(number: int, device: str, trained: bool = False) -> tuple:
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    model = plan.build(initialize=not trained).eval().requires_grad_(False)
    if trained:
        model.load_state_dict(
            load_file(plan.output() / "checkpoints/model.safetensors"), strict=True
        )
    return plan, FusedPreview(
        model.to(
            device=device,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
            memory_format=torch.channels_last,
        )
    ).eval().requires_grad_(False)


def compile_options(number: int, key: str, model: FusedPreview) -> None:
    """Check the SM120 shared memory limit without occupying a GPU."""
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile

    for name in candidates(model, key):
        layer = model.get_submodule(name)
        args = project.arg_names
        signature = {k: "*bf16" if k in args[:4] else "constexpr" for k in args}
        if key == "second":
            signature["skip"] = "*bf16"
        if key == "stem":
            signature["descriptor"] = "*bf16"
        for shape in geometries(layer):
            side = 128 // layer.scale
            values = [
                side,
                side,
                layer.weight.shape[1],
                layer.channels,
                layer.weight.shape[2],
                layer.scale,
                layer.activate,
                layer.residual,
                shape.m,
                shape.n,
                shape.k,
                shape.stages,
                tl.bfloat16,
            ]
            spec = dict(zip(args[6:], values, strict=True))
            spec.update({k: None for k in args[4:6] if signature[k] == "constexpr"})
            source = ASTSource(
                project,
                signature=signature,
                constexprs=spec,
                attrs={
                    (i,): [["tt.divisibility", 16]]
                    for i, k in enumerate(args)
                    if signature[k] == "*bf16"
                },
            )
            program = compile(
                source, target=GPUTarget("cuda", 120, 32), options={"num_warps": shape.warps}
            )
            print(number, name, label(shape), program.metadata.shared, flush=True)
            if program.metadata.shared > 96 * 1024:
                raise ValueError((number, name, shape))


@torch.inference_mode()
def cpu() -> None:
    """Check interior, boundary, residual and descriptor behavior for two images at once."""
    for channels, d, scale, kernel, activate, skip, affine in (
        (24, 128, 2, 5, False, False, True),
        (32, 128, 1, 3, True, False, True),
        (128, 128, 1, 3, True, False, False),
        (64, 128, 1, 3, True, True, False),
        (32, 128, 1, 3, False, True, False),
        (128, 32, 1, 3, True, False, False),
    ):
        x = torch.randn(2, channels, 6, 7).contiguous(memory_format=torch.channels_last)
        conv = nn.Conv2d(channels, d * scale**2, kernel, padding=kernel // 2).eval()
        layer = Projection(conv, scale, activate=activate, residual=0.25)
        expected = torch.pixel_shuffle(conv(x), scale)
        shortcut = None
        if skip:
            shortcut = torch.randn_like(expected).contiguous(memory_format=torch.channels_last)
            expected = shortcut + 0.25 * expected
        context = None
        if affine:
            context = torch.randn(2, d * 2, 1, 1)
            gain, bias = context.chunk(2, dim=1)
            expected = expected * (gain + 1) + bias
        if activate:
            expected = torch.nn.functional.silu(expected)
        for config in [
            Configuration(64, 64, 32, 3, 4, False),
            Configuration(128, 32, 64, 3, 4, False),
        ]:
            out = Feature(layer, config)(x, shortcut, context)
            torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
            print(
                channels,
                d,
                scale,
                kernel,
                label(config),
                float((out - expected).abs().max()),
                flush=True,
            )


@torch.inference_mode()
def run(index: int, mode: str) -> None:
    number, key = CASES[index]
    plan, base = build(number, "cuda" if mode == "run" else "cpu")
    if mode == "compile":
        return compile_options(number, key, base)
    if mode == "shape":
        for name in candidates(base, key):
            layer = base.get_submodule(name)
            print(
                index,
                name,
                list(layer.weight.shape),
                layer.scale,
                layer.activate,
                len(list(geometries(layer))),
            )
        return
    path = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/fusion" / f"prefix_{index}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    frames = inputs(plan)
    example = frames[:1].cuda()
    names = candidates(base, key)
    first = base.get_submodule(names[0])
    reference = ContextPreview(base, fused_rgb=True).capture(example)
    methods = {"original": reference}
    for config in geometries(first):
        model = copy.deepcopy(base)
        for name in names:
            module = Feature(model.get_submodule(name), config)
            model.set_submodule(name, module.eval())
        methods[label(config)] = ContextPreview(model, fused_rgb=True).capture(example)
    trials = measure(frames, reference, methods, 7)
    payload = dict(
        number=number,
        key=key,
        names=names,
        gpu=torch.cuda.get_device_name(),
        shape=list(first.weight.shape),
        trials=trials,
    )
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def trained(number: int, blocks: int) -> None:
    """Take the two most promising feature operations to trained Low decoders."""
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/fusion"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"trained_prefix_{number:04d}.json"
    if path.exists() or blocks < 1:
        raise ValueError((path, blocks))
    plan, base = build(number, "cuda", True)
    frames = inputs(plan)
    example = frames[:1].cuda()
    reference = ContextPreview(base, fused_rgb=True).capture(example)
    methods = {"original": reference}
    targets = candidates(base, "stem" if plan.source == "flux" else "second")
    for k in [32, 64]:
        for m in [64, 128]:
            if k > base.get_submodule(targets[0]).weight.shape[1]:
                continue
            shape = Configuration(m, 64, k, 3, 4, False)
            current = copy.deepcopy(base)
            for key in targets:
                layer = Feature(current.get_submodule(key), shape)
                current.set_submodule(key, layer.eval())
            methods[label(shape)] = ContextPreview(current, fused_rgb=True).capture(example)
    trials = measure(frames, reference, methods, blocks)
    payload = dict(
        number=number,
        names=targets,
        shape=list(base.get_submodule(targets[0]).weight.shape),
        gpu=torch.cuda.get_device_name(),
        trials=trials,
    )
    with path.open("x") as out:
        out.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cpu", "shape", "compile", "run", "trained"])
    parser.add_argument("index", nargs="*", type=int)
    parser.add_argument("--blocks", type=int, default=11)
    args = parser.parse_args()
    torch.manual_seed(4150)
    if args.mode == "trained":
        for number in args.index:
            trained(number, args.blocks)
    elif args.mode == "cpu":
        cpu()
    else:
        for i in args.index or range(8):
            run(i, args.mode)
