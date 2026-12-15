"""Remove fixed sigma conditioning from a one-step AR11 model and check inference fidelity."""

import argparse
import copy
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = "ar11_ayvae"
ROOT = RESEARCH_DIRECTORY / PHASE
sys.path.insert(0, str(ROOT))

from interface import Sampler


class Constant(nn.Module):
    """One modulation vector per layer when the noise level is always one."""

    def __init__(self, value: torch.Tensor) -> None:
        """Frozen [1,D] shifts, scales and residual gates."""
        super().__init__()
        self.value = nn.Parameter(value.contiguous(), requires_grad=False)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        """A [B] time vector used for its batch size. Returns [B,D] expanded values."""
        return self.value.expand(len(condition), -1)


@torch.no_grad()
def before(layer: nn.Linear, shift: torch.Tensor, scale: torch.Tensor) -> None:
    """Absorb [D] normalized channel offsets and relative gains into a [K,D] affine weight."""
    original = layer.weight.float()
    bias = layer.bias.float() + original @ shift.float()
    layer.weight.copy_(original * (1 + scale.float()))
    layer.bias.copy_(bias)


@torch.no_grad()
def after(layer: nn.Linear, gate: torch.Tensor) -> None:
    """Absorb the [K] residual gate into both outputs of a [K,D] affine map."""
    layer.weight.copy_(layer.weight.float() * gate[:, None].float())
    layer.bias.copy_(layer.bias.float() * gate.float())


class FoldedBlock(nn.Module):
    """Transformer with all time dependence absorbed into its existing projections."""

    def __init__(self, block: nn.Module, values: torch.Tensor) -> None:
        """Single-step modulation [1,6D] for a transformer of width D."""
        super().__init__()
        self.core = block
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = values[0].chunk(6)
        before(block.qkv, shift_a, scale_a)
        after(block.attention_output, gate_a)
        before(block.feed_forward_input, shift_f, scale_f)
        after(block.feed_forward_output, gate_f)
        del block.modulation

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Layer-normalized attention and local updates, [B,H,W,D] to the same shape."""
        block = self.core
        tokens = tokens + block._attention(block.norm(tokens))
        return tokens + block._feed_forward(block.norm(tokens))


class FoldedNetwork(nn.Module):
    def __init__(self, model: nn.Module, condition: torch.Tensor) -> None:
        """Use [1,C] fixed time features to transform the network into a single-step model."""
        super().__init__()
        self.source_encoder = model.source_encoder
        self.input_conv = model.input_conv
        self.output_norm = model.output_norm
        self.output = model.output
        self.blocks = nn.ModuleList(
            FoldedBlock(block, block.modulation(condition)) for block in model.blocks
        )
        shift, scale = model.output_modulation(condition)[0].chunk(2)
        before(self.output, shift, scale)

    def velocity(
        self,
        samples: torch.Tensor,
        sigmas: torch.Tensor,
        features: torch.Tensor,
        base: torch.Tensor,
    ) -> torch.Tensor:
        """Noise and base [B,32,H,W], unit time [B], features [B,D,H,W] to a velocity or endpoint [B,32,H,W]."""
        tokens = (self.input_conv(torch.cat((samples, base), 1)) + features).permute(0, 2, 3, 1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.output(self.output_norm(tokens)).permute(0, 3, 1, 2)


@torch.no_grad()
def convert(model: nn.Module, method: str) -> nn.Module:
    """Convert in place, evaluating the fixed embedding in the deployment dtype."""
    if method == "original":
        return model
    condition = model.conditioning(torch.ones(1, device=next(model.parameters()).device))
    if method == "affine":
        return FoldedNetwork(model, condition).eval().requires_grad_(False)
    if method != "constant":
        raise ValueError(method)
    for block in model.blocks:
        block.modulation = Constant(block.modulation(condition))
    model.output_modulation = Constant(model.output_modulation(condition))
    model.conditioning = nn.Identity()
    return model


def original(parent: str, weights: str, effort: int) -> tuple[nn.Module, type[Sampler]]:
    """Construct the measured single-step model, respecting velocity and endpoint prediction."""
    run = load_run(ROOT / "runs" / f"run_{parent}.py")
    if run.steps != 1 or effort not in run.efforts:
        raise ValueError((parent, effort))
    module = sys.modules[run.get_name()]
    state = load_file(run.directory() / "checkpoints" / f"{weights}.safetensors")
    if hasattr(module, "extract"):
        model = module.extract(effort, state)
    else:
        model = module.Network(effort)
        model.load_state_dict(state)
    endpoint = getattr(module, "PREDICT_ENDPOINT", False) or effort in getattr(
        module, "ENDPOINT_EFFORTS", ()
    )
    return model.eval().requires_grad_(False), module.EndpointSampler if endpoint else Sampler


class Probe:
    """Run the unchanged AR11 evaluator on the converted one-step model."""

    steps = 1
    shift = 1.0

    def __init__(self) -> None:
        self.parent = os.getenv("AR11_PARENT", "0009")
        if not (len(self.parent) == 4 and self.parent.isdecimal()):
            raise ValueError(self.parent)
        self.method = os.getenv("AR11_FOLD", "constant")
        if self.method not in ("original", "constant", "affine"):
            raise ValueError(self.method)
        run = load_run(ROOT / "runs" / f"run_{self.parent}.py")
        self.source = run.source
        self.efforts = run.efforts
        self.deterministic = getattr(sys.modules[run.get_name()], "DETERMINISTIC", False)

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return (
            ANALYSIS_OUTPUTS_DIRECTORY
            / PHASE
            / "fold"
            / self.parent
            / self.method
            / ("smoke" if smoke else "full")
        )

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("The fixed-time conversion has no training path")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Sampler:
        if settings["steps"] != 1:
            raise ValueError("Only sigma 1 was compiled into these weights")
        model, factory = original(self.parent, settings["weights"], effort)
        model.to("cuda", torch.bfloat16)
        settings.update(run=f"run_{self.parent}", folding=self.method)
        if self.deterministic:
            settings.update(temperature=0.0, deterministic=True)
        return factory(convert(model, self.method), self.source, settings)


@torch.no_grad()
def compare(parent: str) -> None:
    """Check equivalence in FP32 on the first two Axis crops with two draws each."""
    sys.path.insert(0, str(Path(__file__).parent))
    from coupling import inputs

    run = load_run(ROOT / "runs" / f"run_{parent}.py")
    source, base, noise = [v[:4] for v in inputs(run.source)]
    if getattr(sys.modules[run.get_name()], "DETERMINISTIC", False):
        noise.zero_()
    for effort in run.efforts:
        model, _ = original(parent, "model", effort)
        sigmas = torch.ones(len(noise))
        expected = model.velocity(noise, sigmas, model.source_encoder(source), base)
        for method in ("original", "constant", "affine"):
            candidate = convert(copy.deepcopy(model), method)
            output = candidate.velocity(noise, sigmas, candidate.source_encoder(source), base)
            relative = float((output - expected).norm() / expected.norm())
            assert relative < 1e-4
            print(
                parent,
                effort,
                method,
                sum(p.numel() for p in candidate.parameters()),
                relative,
                flush=True,
            )
            del candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parents", nargs="+")
    arguments = parser.parse_args()
    for parent in arguments.parents:
        compare(parent)
