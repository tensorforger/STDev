"""Export a recorded Taiga decoder as one self-describing BF16 safetensors file."""

import argparse
import hashlib
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    EXPORTS_DIRECTORY,
    RESEARCH_DIRECTORY,
)
from stdev.vaes.taiga import EFFORTS, FORMAT, TaigaDecoder, decoder_name
from stdev.weights import weight_path

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from interface import Plan


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def statistics(source: str) -> dict:
    """Store the encoder's raw-to-normalized convention, independent of the native decoder."""
    path = weight_path(f"{source if source == 'h3' else 'flux2'}_vae")
    configuration = json.loads((path.parent / "config.json").read_text())
    if source == "h3":
        return dict(mean=configuration["latents_mean"], std=configuration["latents_std"])
    with safe_open(path, framework="pt", device="cpu") as package:
        mean = package.get_tensor("bn.running_mean").float()
        variance = package.get_tensor("bn.running_var").float()
    return dict(
        mean=mean.tolist(), std=(variance + configuration["batch_norm_eps"]).sqrt().tolist()
    )


def network(plan: Plan, state: dict[str, Tensor]) -> tuple[str, dict, dict[str, Tensor]]:
    """Map training-only module names to the standalone decoder without changing any weight values."""
    options = plan.network
    if plan.architecture == "supported_v1":
        from supported_v1 import network as supported_network

        architecture, settings = supported_network(plan)
        return architecture, settings, state
    if plan.architecture in (
        "transport_v1",
        "transport_v2",
        "transport_v3",
        "transport_v4",
        "transport_v5",
        "transport_v6",
        "transport_v7",
        "transport_v8",
        "transport_v9",
        "transport_v10",
        "bridge_v1",
        "bridge_v2",
        "bridge_v3",
        "bridge_v4",
    ):
        return plan.architecture.split("_")[0], dict(options), state
    if plan.architecture in ("conditioned_v1", "field_v1", "field_v2"):
        from field_v1 import DEFAULTS, rename

        return "direct", DEFAULTS | options, rename(state)
    if plan.architecture == "pyramid_v1":
        defaults = dict(kind="conv", width=192, depth=4, middle=96, fine=48)
    elif plan.architecture in (
        "lite_v1",
        "swift_v1",
        "swift_v2",
        "packed_v1",
        "compact_v1",
        "thin_v1",
        "direct_v1",
    ):
        defaults = dict(kind="preview", width=128, depth=2, middle=64, fine=32)
    else:
        raise ValueError(plan.architecture)
    return "direct", defaults | options, state


def convert(
    plan: Plan, checkpoint: str, effort: str, settings: dict
) -> tuple[dict, dict[str, Tensor]]:
    """Retain the exact BF16 inference tensors and the source checkpoint identity."""
    file = plan.output() / "checkpoints" / (checkpoint + ".safetensors")
    with safe_open(file, framework="pt") as package:
        metadata = package.metadata()
    if json.loads(metadata["taiga.plan"]) != asdict(plan):
        raise ValueError(f"Run description has changed since {file}")
    architecture, options, weights = network(plan, load_file(file))
    allowed = {
        "transport": {"noise", "calls", "shift", "correction"},
        "bridge": {"noise"},
        "direct": set(),
    }
    if not set(settings).issubset(allowed[architecture]):
        raise ValueError(f"Incompatible sampling options for {architecture}")
    spec = dict(
        source=plan.source,
        effort=effort,
        architecture=architecture,
        network=options | settings,
        normalization=statistics(plan.source),
        precision="bfloat16",
        run=plan.name,
        checkpoint=checkpoint,
        steps=int(metadata["taiga.steps"]),
        checkpoint_sha256=digest(file),
    )
    output = {
        k: v.bfloat16().contiguous() if v.is_floating_point() else v.contiguous()
        for k, v in weights.items()
    }
    if not all(value.isfinite().all() for value in output.values()):
        raise ValueError("Non-finite exported tensor")
    return spec, output


@torch.inference_mode()
def validate(path: Path, plan: Plan, spec: dict) -> float:
    """Compare the deployed decoder against its research implementation on a non-square cropped code."""
    native = TaigaDecoder(path, device="cpu", dtype=torch.float32)
    parent = plan.build(initialize=False)
    state = load_file(plan.output() / "checkpoints" / f"{spec['checkpoint']}.safetensors")
    parent.load_state_dict(state, strict=True)
    parent.eval().requires_grad_(False).to(
        dtype=torch.bfloat16, memory_format=torch.channels_last
    ).float()
    for field in ("noise", "calls", "shift", "correction"):
        if field in spec["network"]:
            setattr(parent, field, spec["network"][field])
    if hasattr(parent, "temperature"):
        parent.temperature.fill_(parent.noise)
    stride = native.stride
    data = BENCHMARK_DATA_DIRECTORY / "taiga_4klsdb_tail" / f"{plan.source}.npy"
    codes = torch.from_numpy(
        np.load(data, mmap_mode="c")[:1, :, : 160 // stride, : 224 // stride]
    ).float()
    module = importlib.import_module(
        "tile_v1" if plan.architecture == "pyramid_v1" else plan.architecture
    )
    torch.manual_seed(91)
    expected = module.decode(parent, codes, core=0)
    torch.manual_seed(91)
    actual = native(codes.unsqueeze(2))
    torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
    if native.source == "flux":
        raw = torch.nn.functional.pixel_shuffle(
            torch.nn.functional.pixel_unshuffle(codes, 2) * native.std + native.mean, 2
        )
    else:
        raw = codes * native.std + native.mean
    torch.testing.assert_close(native.normalize(raw), codes, atol=1e-6, rtol=1e-6)
    if spec["architecture"] != "direct":
        torch.testing.assert_close(native.decode(codes, seed=91), actual, atol=1e-5, rtol=1e-5)
    return float((expected - actual).abs().max())


def export(number: int, checkpoint: str, effort: str | None, settings: dict, trial: bool) -> dict:
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    effort = effort or plan.effort
    folder = (
        ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "packages" / plan.name
        if trial
        else EXPORTS_DIRECTORY
    )
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / decoder_name(plan.source, effort)
    spec, weights = convert(plan, checkpoint, effort, settings)
    metadata = dict(format=FORMAT, taiga=json.dumps(spec, sort_keys=True, separators=(",", ":")))
    temporary = path.with_suffix(".tmp")
    save_file(weights, temporary, metadata=metadata)
    del weights
    error = validate(temporary, plan, spec)
    sha = digest(temporary)
    if path.exists() and digest(path) != sha:
        with safe_open(path, framework="pt") as existing:
            if existing.metadata() != metadata:
                raise FileExistsError(path)
        before, after = load_file(path), load_file(temporary)
        if before.keys() != after.keys() or any(
            not torch.equal(before[key], value) for key, value in after.items()
        ):
            raise FileExistsError(path)
        temporary.unlink()
        sha = digest(path)
    else:
        temporary.replace(path)
    return dict(
        file=path.name,
        sha256=sha,
        bytes=path.stat().st_size,
        error=error,
        **{k: v for k, v in spec.items() if k != "normalization"},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("number", type=int)
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--effort", choices=EFFORTS)
    parser.add_argument(
        "--trial",
        action="store_true",
        help="Write an analysis package outside of the final release",
    )
    parser.add_argument("--noise", type=float)
    parser.add_argument("--calls", type=int)
    parser.add_argument("--shift", type=float)
    parser.add_argument("--correction", type=float)
    args = parser.parse_args()
    settings = {
        k: v
        for k, v in vars(args).items()
        if k in ("noise", "calls", "shift", "correction") and v is not None
    }
    torch.set_num_threads(5)
    print(
        json.dumps(export(args.number, args.checkpoint, args.effort, settings, args.trial)),
        flush=True,
    )


if __name__ == "__main__":
    main()
