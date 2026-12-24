"""Swap the translator and Ay RGB decoder in earlier Taiga High checkpoints on held-out crops."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ar12_taiga"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from full_reference import build, measure
from noise_response import PHASE, TAIL
from reconstruction_v1 import signature
from transfer_readouts import middle, render

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "q013_taiga_components"
SEED = 2981


def read(number: int, weights: str) -> Transport:
    """Load original FP32 weights before any comparisons or precision changes."""
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    model = plan.build(initialize=weights == "initial")
    if weights != "initial":
        model.load_state_dict(load_file(plan.output() / "checkpoints" / f"{weights}.safetensors"))
    if not isinstance(model, Transport) or model.native_skip:
        raise ValueError(number)
    return model.eval().requires_grad_(False)


def identical(left: nn.Module, right: nn.Module) -> None:
    """Assert bit identity, including buffers and full FP32 weights."""
    first = left.state_dict()
    second = right.state_dict()
    if first.keys() != second.keys():
        raise ValueError("Different state dicts")
    for key, tensor in first.items():
        other = second[key]
        if tensor.dtype != other.dtype or not torch.equal(tensor, other):
            raise ValueError(key)


def models_for(source: str, study: str) -> tuple[dict[str, Transport], dict]:
    """Use the native ancestor of each checkpoint at one common sampler per comparison."""
    index = ("h3", "flux").index(source)
    if study == "early":
        original = read(52 + index, "initial")
        identical(original, read(56 + index, "initial"))
        velocity = read(52 + index, "model")
        identical(original.rgb, velocity.rgb)
        fitted = read(56 + index, "model")
        models = {"original": original, "velocity": velocity, "fitted": fitted}
    elif study == "cross_matched":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evaluate import assemble

        original, _ = assemble(source, "original")
        fitted, _ = assemble(source, "joint")
        other, _ = assemble(("flux", "h3")[index], "joint")
        models = {"original": original, "fitted": fitted, "other": other}
    else:
        original = read((52, 59)[index], "initial")
        fitted = read(188 + index, ("ema", "model")[index])
        fitted.correction = (0.66, 0.4)[index]
        fitted.noise = (1.0, 0.75)[index]
        models = {"original": original, "fitted": fitted}
        if study == "cross_selected":
            models["other"] = read(189 - index, ("model", "ema")[index])
    keys = ("calls", "shift", "correction", "noise")
    recipe = {key: getattr(fitted, key) for key in keys}
    fingerprints = {}
    for name, model in models.items():
        for key, value in recipe.items():
            setattr(model, key, value)
        fingerprints[name] = dict(
            translator=signature(model.predictor), decoder=signature(model.rgb)
        )
    for model in models.values():
        model.eval().requires_grad_(False).to(
            dtype=torch.bfloat16, memory_format=torch.channels_last
        )
    for name, model in models.items():
        if name == "other":
            continue
        identical(original.align, model.align)
        for key in ("center", "scale", "std"):
            if not torch.equal(getattr(original, key), getattr(model, key)):
                raise ValueError((name, key))
    return models, dict(fingerprints=fingerprints, sampler=recipe)


@torch.inference_mode()
def compare(source: str, study: str, count: int) -> None:
    """Run common-noise comparisons in the 256-pixel center with 64 pixels of context."""
    models, audit = models_for(source, study)
    print(source, study, audit, flush=True)
    network = build(torch.device("cpu"))
    codes = np.load(TAIL / f"{source}.npy", mmap_mode="c")
    truth = np.load(TAIL / "rgb.npy", mmap_mode="c")
    if count <= 0 or count % 4 or count > len(truth):
        raise ValueError(count)
    generator = torch.Generator().manual_seed(SEED)
    series = {}
    translators = ("fitted",) if "other" in models else tuple(models)
    decoders = ("original", "fitted", "other") if "other" in models else ("original", "fitted")
    for start in range(0, count, 4):
        indices = slice(start, start + 4)
        frame = torch.from_numpy(codes[indices]).to(
            dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        target = (
            torch.from_numpy(truth[indices, 384:640, 384:640]).permute(0, 3, 1, 2).float() / 255
        )
        noise = torch.randn(4, 32, 48, 48, generator=generator) * models["fitted"].noise
        for name in translators:
            translator = models[name]
            base = middle(translator.base(frame), 8)
            context = translator.guidance(middle(translator.context(frame), 16))
            prediction = translator.sample(base, context, noise)
            for head in decoders:
                pixels = render(models[head], prediction)
                scores = measure(pixels, target, network)
                scores["psnr"] = -10 * (pixels - target).double().square().mean((1, 2, 3)).log10()
                row = series.setdefault(name + "_" + head, {})
                for metric, values in scores.items():
                    row.setdefault(metric, []).extend(values.tolist())
    summary = {}
    for key, row in series.items():
        summary[key] = {metric: float(np.mean(values)) for metric, values in row.items()}
    print(json.dumps(summary), flush=True)
    report = dict(
        source=source,
        study=study,
        seed=SEED,
        count=count,
        hff=None,
        **audit,
        dataset=TAIL.name,
        series=series,
        summary=summary,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"legacy_{source}_{study}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument("study", choices=("early", "selected", "cross_selected", "cross_matched"))
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    compare(args.source, args.study, args.count)
