"""Store three fixed-time AR11 upscalers together and select a path at inference."""

import argparse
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
from bundle import DATA, DESTINATION, EmbeddedCoordinates, OneStep, run_path
from fold import convert

VERSION = "ar11-family-1"
EFFORTS = (100, 20, 5)
SNAPSHOTS = ("model", "minute_02", "minute_05", "minute_15", "minute_25", "minute_27")


def family_path(parent: str, weights: str = "model") -> Path:
    if weights not in SNAPSHOTS:
        raise ValueError(weights)
    suffix = "" if weights == "model" else f"_{weights}"
    return DESTINATION / f"{parent}{suffix}_family.safetensors"


class Family(nn.Module):
    """Eagerly load all three paths for switching, or load a single path at lower memory cost."""

    def __init__(self, choices: dict[int, OneStep]) -> None:
        super().__init__()
        self.paths = nn.ModuleDict({str(level): value for level, value in choices.items()})

    def forward(self, inputs: torch.Tensor, noise: torch.Tensor, effort: int) -> torch.Tensor:
        """FP32 raw Ay inputs [B,32,64,64], unit Gaussian [B,32,128,128] to raw Ay means [B,32,128,128]."""
        if str(effort) not in self.paths:
            raise ValueError(f"Choose one of the loaded efforts {tuple(self.paths.keys())}")
        return self.paths[str(effort)](inputs, noise)


def mode(module: ModuleType) -> str:
    """Preserve prefix sharing by keeping only static modulation vectors for shared paths."""
    return "affine" if getattr(module, "SHARING", "independent") == "independent" else "constant"


def owner(module: ModuleType, effort: int, name: str) -> int:
    if mode(module) == "constant" and not name.endswith(".value") and module.shared(name):
        return EFFORTS[0]
    return effort


def create_paths(
    module: ModuleType,
    state: dict[str, torch.Tensor],
    coordinates: EmbeddedCoordinates,
    device: str,
) -> Family:
    """Convert the three paths from a training state of named model tensors in FP32."""
    paths = {}
    for effort in EFFORTS:
        network = module.extract(effort, state).eval().requires_grad_(False)
        converted = convert(network.to(device, torch.bfloat16), mode(module))
        endpoint = effort in getattr(module, "ENDPOINT_EFFORTS", ())
        paths[effort] = OneStep(converted, coordinates, endpoint)
    return Family(paths).eval().requires_grad_(False)


def persist(file: Path, module: ModuleType, model: Family, metadata: dict[str, str]) -> int:
    """Serialize each owned projection once, with a single set of FP32 coordinates."""
    tensors = {}
    count = 0
    for effort in EFFORTS:
        branch = model.paths[str(effort)]
        if effort == EFFORTS[0]:
            tensors.update(
                {f"coordinates.{key}": value for key, value in branch.coordinates.stats.items()}
            )
        for name, value in branch.network.state_dict().items():
            if owner(module, effort, name) == effort:
                tensors[f"{effort}.{name}"] = value.contiguous()
                count += value.numel()
    save_file(tensors, file, metadata=metadata)
    return count


def restore(file: Path, module: ModuleType, device: str, effort: int | None) -> Family:
    """Read only the requested paths. Shared prefix slices become ordinary dense weights."""
    selected = EFFORTS if effort is None else (effort,)
    if not set(selected).issubset(EFFORTS):
        raise ValueError(selected)
    with safe_open(file, framework="pt") as data:
        coordinates = EmbeddedCoordinates(
            "low",
            {
                name: data.get_tensor(f"coordinates.{name}")
                for name in ("center", "scale", "residual")
            },
        )
        paths = {}
        for level in selected:
            template = module.network_at(level).eval().requires_grad_(False)
            model = convert(template, mode(module)).bfloat16()
            values = {}
            for name, value in model.state_dict().items():
                key = owner(module, level, name)
                tensor = data.get_tensor(f"{key}.{name}")
                if key != level:
                    tensor = module.project(name, tensor, value.shape)
                if tensor.dtype != value.dtype or tensor.shape != value.shape:
                    raise ValueError(f"Invalid parameter {level}.{name}")
                values[name] = tensor
            model.load_state_dict(values)
            paths[level] = OneStep(
                model, coordinates, level in getattr(module, "ENDPOINT_EFFORTS", ())
            )
    return Family(paths).eval().requires_grad_(False).to(device)


def load_family(path: Path, device: str = "cuda", effort: int | None = None) -> Family:
    """Restore a bundle with its original run definition, without the training dataset or checkpoints."""
    with safe_open(path, framework="pt") as data:
        metadata = data.metadata()
    if metadata["version"] != VERSION:
        raise ValueError(metadata["version"])
    script = run_path(metadata["parent"])
    if hashlib.sha256(script.read_bytes()).hexdigest() != metadata["run_sha256"]:
        raise ValueError("This bundle needs the original architecture definition")
    run = load_run(script)
    module = sys.modules[run.get_name()]
    if (
        run.source != "low"
        or run.efforts != EFFORTS
        or run.steps != 1
        or metadata["conversion"] != mode(module)
    ):
        raise ValueError(metadata)
    return restore(path, module, device, effort)


@torch.no_grad()
def pack(parent: str, device: str = "cuda", weights: str = "model") -> dict:
    script = run_path(parent)
    run = load_run(script)
    if run.source != "low" or run.efforts != EFFORTS or run.steps != 1:
        raise ValueError(f"Expected a three-effort one-step Ay upscaler, got {parent}")
    module = sys.modules[run.get_name()]
    file = family_path(parent, weights)
    if weights == "minute_05" and hasattr(module, "FULL_SECONDS"):
        raise ValueError("Both compact paths are still at random initialization at this snapshot")
    checkpoint = run.directory() / "checkpoints" / f"{weights}.safetensors"
    stats = load_file(DATA / "low.safetensors", device=device)
    coordinates = EmbeddedCoordinates(
        "low", {name: stats[name] for name in ("center", "scale", "residual")}
    )
    model = create_paths(module, load_file(checkpoint), coordinates, device)
    metadata = dict(
        version=VERSION,
        parent=parent,
        weights=weights,
        run_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        conversion=mode(module),
        device=device,
    )
    DESTINATION.mkdir(exist_ok=True, parents=True)
    count = persist(file, module, model, metadata)
    restored = load_family(file, device)
    codes = np.load(BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae" / "low_rgb.npy", mmap_mode="c")
    inputs = torch.from_numpy(codes[:1]).to(device)
    noise = torch.randn(
        (1, 32, 128, 128), device=device, generator=torch.Generator(device=device).manual_seed(0)
    )
    counts = {}
    for level in EFFORTS:
        expected = model(inputs, noise, level)
        assert expected.isfinite().all() and expected.shape == noise.shape
        single = load_family(file, device, level)
        assert list(single.paths) == [str(level)]
        for trial in (restored, single):
            candidate = trial.paths[str(level)]
            counts[level] = sum(parameter.numel() for parameter in candidate.parameters())
            for key, source in model.paths[str(level)].state_dict().items():
                torch.testing.assert_close(candidate.state_dict()[key], source, atol=0, rtol=0)
            torch.testing.assert_close(trial(inputs, noise, level), expected, atol=0, rtol=0)
    record = dict(
        metadata=metadata,
        parameters=count,
        active=counts,
        bytes=file.stat().st_size,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        file=file.name,
    )
    file.with_suffix(".json").write_text(json.dumps(record, indent=2))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", choices=SNAPSHOTS, default="model")
    args = parser.parse_args()
    for parent in args.parents:
        print(pack(parent, args.device, args.checkpoint), flush=True)


if __name__ == "__main__":
    main()
