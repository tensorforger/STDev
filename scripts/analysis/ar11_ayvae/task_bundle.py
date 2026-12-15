"""Pack a shared AyVAE model with a choice of calibrated two-call or trained one-call paths."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from bundle import DATA, DESTINATION, EmbeddedCoordinates, run_path
from fit_readout import full_directory, project

VERSION = "ar11-multitask-1"


class TaskTime(nn.Module):
    """Select precomputed shift, scale and gate parameters by task and position in a fixed trajectory."""

    def __init__(self, tasks: dict[str, dict]) -> None:
        super().__init__()
        self.indices = {name: index * 2 for index, name in enumerate(tasks)}

    def forward(self, sigmas: torch.Tensor, source_name: str) -> torch.Tensor:
        """[B] times starting at one to [B] task-specific embedding indices."""
        return (sigmas < 1).long() + self.indices[source_name]


class TaskModel(nn.Module):
    """One transformer and source-specific inputs, time constants and output projections."""

    def __init__(
        self,
        network: nn.Module,
        coordinates: dict[str, EmbeddedCoordinates],
        tasks: dict[str, dict],
        readouts: dict[str, dict[str, torch.Tensor]],
    ) -> None:
        """Readout dictionaries contain [32,96,K,K] coefficients and [32] bias for two-call paths."""
        super().__init__()
        self.network = network
        self.coordinates = nn.ModuleDict(coordinates)
        self.tasks = tasks
        for name, table in readouts.items():
            for key, tensor in table.items():
                self.register_buffer(f"{name}_{key}", tensor)

    def forward(self, inputs: torch.Tensor, noise: torch.Tensor, source_name: str) -> torch.Tensor:
        """Raw source means [B,C,H,W] and unit noise [B,32,128,128] to raw Ay means [B,32,128,128].

        Sources are Qwen [B,64,64,64], FLUX.2 [B,32,128,128] or low Ay [B,32,64,64].
        The deterministic branches ignore noise. All external tensors are FP32.
        """
        task = self.tasks[source_name]
        coords = self.coordinates[source_name]
        source, base = coords.prepare(inputs)
        dtype = self.network.input_conv.weight.dtype
        encoded = self.network.source_encoder(source.to(dtype), source_name)
        anchor = base.to(dtype)

        def evaluate(samples: torch.Tensor, sigma: float) -> torch.Tensor:
            """[B,32,128,128] residual at sigma to same-shape FP32 velocity."""
            times = torch.full((len(samples),), sigma, device=samples.device, dtype=torch.float32)
            return self.network.evaluate_paths(
                samples.to(dtype), times, encoded, anchor, (len(self.network.blocks),), source_name
            )[0].float()

        initial = torch.zeros_like(noise) if task["kind"] == "deterministic" else noise
        first = evaluate(initial, 1.0)
        if task["kind"] == "readout":
            sigma = task["sigma"]
            second = evaluate(initial + (sigma - 1.0) * first, sigma)
            residual = project(
                torch.cat((initial, first, second), dim=1),
                getattr(self, f"{source_name}_weight"),
                getattr(self, f"{source_name}_bias"),
            )
        else:
            residual = initial - first
        return coords.restore(residual, base)


@torch.no_grad()
def freeze(network: nn.Module, tasks: dict[str, dict]) -> nn.Module:
    """Evaluate every learned modulation at each requested task's one or two inference times."""
    device = network.input_conv.weight.device
    rows = []
    for source, task in tasks.items():
        first = network.conditioning(torch.ones(1, device=device), source)
        second = first
        if task["kind"] == "readout":
            second = network.conditioning(torch.full((1,), task["sigma"], device=device), source)
        rows.extend((first, second))

    def fixed(layer: nn.Module) -> nn.Embedding:
        values = torch.cat([layer(item) for item in rows])
        return nn.Embedding.from_pretrained(values, freeze=True)

    for block in network.blocks:
        block.modulation = fixed(block.modulation)
    network.output_modulation = fixed(network.output_modulation)
    network.conditioning = TaskTime(tasks)
    return network


def coordinates_for(name: str, device: str) -> EmbeddedCoordinates:
    stats = load_file(DATA / f"{name}.safetensors", device=device)
    keys = ["center", "scale", "residual"]
    if name != "low":
        keys.extend(("source_center", "source_scale", "kernel", "bias"))
    return EmbeddedCoordinates(name, {key: stats[key] for key in keys})


def task_parameters(parent: str, module: ModuleType, digest: str) -> tuple[dict, dict]:
    tasks = {}
    readouts = {}
    for source in module.SOURCES:
        if hasattr(module, "DETERMINISTIC") and source != "low":
            tasks[source] = dict(kind="deterministic")
        elif getattr(module.Run, "steps") == 1 and not hasattr(module, "DETERMINISTIC"):
            tasks[source] = dict(kind="one_step")
        else:
            folder = full_directory(parent, source, "model")
            label = json.loads((folder / "summary.json").read_text())["selected"]["2"]
            info = json.loads((folder / f"{label}.json").read_text())
            if info["teacher"] != digest or info["source"] != source or info["calls"] != 2:
                raise ValueError(f"Incorrect fit for {parent} {source}")
            tasks[source] = dict(kind="readout", sigma=info["sigma"], label=label)
            readouts[source] = load_file(folder / f"{label}.safetensors")
    return tasks, readouts


def structure(parent: str, tasks: dict, device: str) -> nn.Module:
    run = load_run(run_path(parent))
    module = sys.modules[run.get_name()]
    if tuple(tasks) != module.SOURCES:
        raise ValueError("Bundle tasks must match the run definition")
    return module.Network(module.DEPTH).to(device, torch.bfloat16).eval().requires_grad_(False)


def load_tasks(file: Path, device: str = "cuda") -> TaskModel:
    """Reload a joint bundle with the original architecture, with no training data or checkpoints."""
    with safe_open(file, framework="pt") as data:
        info = data.metadata()
        if info["version"] != VERSION:
            raise ValueError(info["version"])
        script = run_path(info["parent"])
        if hashlib.sha256(script.read_bytes()).hexdigest() != info["run_sha256"]:
            raise ValueError("Use the original run definition")
        tasks = json.loads(info["tasks"])
        model = structure(info["parent"], tasks, "cpu")
        model.conditioning = TaskTime(tasks)
        for block in model.blocks:
            block.modulation = nn.Embedding(
                2 * len(tasks), block.modulation[1].out_features, dtype=torch.bfloat16
            )
        model.output_modulation = nn.Embedding(
            2 * len(tasks), model.output_modulation[1].out_features, dtype=torch.bfloat16
        )
        state = {name: data.get_tensor(name) for name in data.keys()}
    coordinates = {}
    readouts = {}
    for source, task in tasks.items():
        prefix = f"coordinates.{source}.table_"
        coordinates[source] = EmbeddedCoordinates(
            source, {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
        )
        if task["kind"] == "readout":
            readouts[source] = {k: state[f"{source}_{k}"] for k in ("weight", "bias")}
    result = TaskModel(model, coordinates, tasks, readouts)
    result.load_state_dict(state)
    return result.to(device).eval().requires_grad_(False)


@torch.no_grad()
def persist(model: TaskModel, path: Path, parent: str, digest: str) -> None:
    metadata = dict(
        version=VERSION,
        parent=parent,
        weights_sha256=digest,
        run_sha256=hashlib.sha256(run_path(parent).read_bytes()).hexdigest(),
        tasks=json.dumps(model.tasks),
    )
    save_file(
        {key: value.contiguous() for key, value in model.state_dict().items()},
        path,
        metadata=metadata,
    )


@torch.no_grad()
def verify(
    reference: TaskModel, model: TaskModel, restored: TaskModel, device: str, side: int = 128
) -> dict:
    """Check exact reload and report numerical deviation from the unconverted common transformer."""
    state = restored.state_dict()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    inputs = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae"
    noise = torch.randn(
        (1, 32, side, side), generator=torch.Generator(device=device).manual_seed(0), device=device
    )
    results = {}
    for source in model.tasks:
        limit = side if source == "flux" else side // 2
        codes = np.load(inputs / f"{source}_rgb.npy", mmap_mode="c")
        raw = torch.from_numpy(codes[:1, :, :limit, :limit].copy()).to(device)
        original = reference(raw, noise, source)
        expected = model(raw, noise, source)
        actual = restored(raw, noise, source)
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        error = (actual - original).float()
        results[source] = dict(
            rms=error.square().mean().sqrt().item(), maximum=error.abs().max().item()
        )
    return results


@torch.no_grad()
def pack(parent: str, device: str = "cuda") -> dict:
    run = load_run(run_path(parent))
    module = sys.modules[run.get_name()]
    if not hasattr(module, "SOURCES"):
        raise ValueError(f"Expected a multi-source network, got {parent}")
    weights = run.directory() / "checkpoints/model.safetensors"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    tasks, readouts = task_parameters(parent, module, digest)
    network = structure(parent, tasks, device)
    network.load_state_dict(load_file(weights))
    coordinates = {key: coordinates_for(key, device) for key in tasks}
    reference = (
        TaskModel(network, coordinates, tasks, readouts).to(device).eval().requires_grad_(False)
    )
    model = copy.deepcopy(reference)
    freeze(model.network, tasks)
    path = DESTINATION / f"{parent}_tasks.safetensors"
    path.parent.mkdir(exist_ok=True, parents=True)
    persist(model, path, parent, digest)
    restored = load_tasks(path, device)
    errors = verify(reference, model, restored, device)
    record = dict(
        parent=parent,
        tasks=tasks,
        bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        errors=errors,
    )
    path.with_suffix(".json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(pack(args.parent, args.device))


if __name__ == "__main__":
    main()
