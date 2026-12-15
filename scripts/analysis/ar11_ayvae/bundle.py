"""Pack a fixed one-step AR11 network and its source normalization for local inference experiments."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fold import PHASE, ROOT, convert, original
from interface import DATA, Coordinates, Sampler

DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "bundles"
VERSION = "ar11-one-step-1"
DETERMINISTIC_VERSION = "ar11-deterministic-1"


class EmbeddedCoordinates(nn.Module, Coordinates):
    """Retain the phase's FP32 source preparation and target restoration functions."""

    def __init__(self, source: str, values: dict[str, torch.Tensor]) -> None:
        """FP32 [1,C,1,1] channel statistics and optional [Cout,Cin,3,3] projection and [Cout] bias."""
        nn.Module.__init__(self)
        self.source = source
        for key, value in values.items():
            self.register_buffer("table_" + key, value)

    @property
    def stats(self) -> dict[str, torch.Tensor]:
        """Dictionary of normalization tensors with broadcastable channel axes and the source kernel."""
        return {key.removeprefix("table_"): value for key, value in self.named_buffers()}


class OneStep(nn.Module):
    """Predict raw Ay RGB means with either explicit noise or a fixed zero start."""

    def __init__(
        self,
        network: nn.Module,
        coordinates: EmbeddedCoordinates,
        endpoint: bool,
        deterministic: bool = False,
    ) -> None:
        super().__init__()
        self.network = network
        self.coordinates = coordinates
        self.endpoint = endpoint
        self.deterministic = deterministic

    def forward(self, inputs: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """FP32 [B,C,H,W] source codes and unit Gaussian [B,32,128,128] to FP32 raw [B,32,128,128] Ay codes.

        Use raw Ay [B,32,64,64], Qwen [B,64,64,64] or FLUX.2 [B,32,128,128]
        in the same VAE wrapper coordinates as the AR11 training data. Deterministic
        translators ignore noise and also accept a source alone.
        """
        source, base = self.coordinates.prepare(inputs)
        if self.deterministic:
            noise = torch.zeros_like(base)
        elif noise is None or noise.shape != base.shape:
            raise ValueError(
                f"Stochastic inference requires a noise draw of shape {tuple(base.shape)}"
            )
        dtype = self.network.input_conv.weight.dtype
        features = self.network.source_encoder(source.to(dtype))
        sigmas = torch.ones(len(inputs), device=inputs.device)
        prediction = self.network.velocity(
            noise.to(dtype), sigmas, features, base.to(dtype)
        ).float()
        residual = prediction if self.endpoint else noise - prediction
        return self.coordinates.restore(residual, base)


def run_path(parent: str) -> Path:
    if len(parent) != 4 or not parent.isdecimal():
        raise ValueError(parent)
    return ROOT / "runs" / f"run_{parent}.py"


def load_bundle(path: Path, device: str = "cuda") -> OneStep:
    """Restore using the local research run code without any training data or original weight file."""
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata()
        if metadata["version"] not in (VERSION, DETERMINISTIC_VERSION):
            raise ValueError(metadata["version"])
        script = run_path(metadata["parent"])
        if hashlib.sha256(script.read_bytes()).hexdigest() != metadata["run_sha256"]:
            raise ValueError("This bundle needs the original architecture definition")
        run = load_run(script)
        effort = int(metadata["effort"])
        if run.steps != 1 or effort not in run.efforts or run.source != metadata["source"]:
            raise ValueError(metadata)
        module = sys.modules[run.get_name()]
        deterministic = metadata["version"] == DETERMINISTIC_VERSION
        if deterministic != getattr(module, "DETERMINISTIC", False):
            raise ValueError("The sampling convention must match the run definition")
        model = (
            module.network_at(effort) if hasattr(module, "network_at") else module.Network(effort)
        )
        network = convert(model.eval().requires_grad_(False), "affine").bfloat16()
        coordinates = EmbeddedCoordinates(
            run.source,
            {
                key.removeprefix("coordinates.table_"): file.get_tensor(key)
                for key in file.keys()
                if key.startswith("coordinates.")
            },
        )
        result = OneStep(network, coordinates, metadata["prediction"] == "endpoint", deterministic)
        result.load_state_dict({key: file.get_tensor(key) for key in file.keys()})
    return result.eval().requires_grad_(False).to(device)


@torch.no_grad()
def pack(parent: str, effort: int, device: str = "cuda") -> dict:
    file = run_path(parent)
    run = load_run(file)
    model, factory = original(parent, "model", effort)
    module = sys.modules[run.get_name()]
    if hasattr(module, "SOURCES"):
        raise ValueError("Use task_bundle.py for a multi-source model")
    deterministic = getattr(module, "DETERMINISTIC", False)
    network = convert(model.to(device, torch.bfloat16), "affine")
    stats = load_file(DATA / f"{run.source}.safetensors", device=device)
    required = ["center", "scale", "residual"]
    if run.source != "low":
        required.extend(["source_center", "source_scale", "kernel", "bias"])
    coordinates = EmbeddedCoordinates(run.source, {key: stats[key] for key in required})
    wrapper = OneStep(network, coordinates, factory is not Sampler, deterministic).eval()
    DESTINATION.mkdir(exist_ok=True, parents=True)
    path = DESTINATION / f"{parent}_{effort}_affine.safetensors"
    metadata = dict(
        version=DETERMINISTIC_VERSION if deterministic else VERSION,
        parent=parent,
        effort=str(effort),
        source=run.source,
        run_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256(
            (run.directory() / "checkpoints" / "model.safetensors").read_bytes()
        ).hexdigest(),
        deployment_device=device,
        prediction="endpoint" if wrapper.endpoint else "velocity",
    )
    save_file({k: v.contiguous() for k, v in wrapper.state_dict().items()}, path, metadata=metadata)
    restored = load_bundle(path, device)
    for name, value in wrapper.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    codes = np.load(
        BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae" / f"{run.source}_rgb.npy", mmap_mode="c"
    )
    inputs = torch.from_numpy(codes[:1]).to(device)
    noise = torch.randn(
        (1, 32, 128, 128), device=device, generator=torch.Generator(device=device).manual_seed(0)
    )
    reference = wrapper(inputs, noise)
    observed = restored(inputs, noise)
    assert observed.shape == noise.shape and observed.isfinite().all()
    torch.testing.assert_close(observed, reference, atol=0, rtol=0)
    if deterministic:
        torch.testing.assert_close(restored(inputs), reference, atol=0, rtol=0)
    record = dict(
        metadata=metadata,
        file=path.name,
        bytes=path.stat().st_size,
        parameters=sum(p.numel() for p in restored.parameters()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    path.with_suffix(".json").write_text(json.dumps(record, indent=2))
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parents", nargs="+")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for parent in args.parents:
        run = load_run(run_path(parent))
        for effort in run.efforts:
            print(pack(parent, effort, args.device), flush=True)


if __name__ == "__main__":
    main()
