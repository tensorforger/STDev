"""Prepare immutable decoder substitutions and check that all original codes can be reused."""

import re
import sys
from pathlib import Path

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from legacy import PHASE, frozen_owner, hash_file, replace_color, replace_grayscale

sys.path.insert(0, str(PHASE / "learnability"))
from probe import DATASET, source

ENCODER_LAYERS = (
    "rgb.encoder.",
    "alpha.encoder.",
    "alpha.stem.",
    "alpha.down.",
    "alpha.to_code.",
    "alpha.encode_links.",
    "alpha_input.",
    "extension.",
)


def original(name: str) -> tuple[nn.Module, str]:
    """Build the trained full-precision network and retain the original checkpoint identity."""
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    path = experiment.directory() / "checkpoints" / "model.pt"
    model = experiment.build().eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
    return model, hash_file(path)


def encoder_state(parent: nn.Module, candidate: nn.Module) -> None:
    """Refuse a direct swap unless the serialized encoder parameters match in both directions."""
    assert parent.latent_channels == candidate.latent_channels
    reference = parent.state_dict()
    proposed = candidate.state_dict()
    first = {k for k in reference if k.startswith(ENCODER_LAYERS)}
    second = {k for k in proposed if k.startswith(ENCODER_LAYERS)}
    assert first == second and any(k.startswith("rgb.encoder.") for k in first)
    for k in first:
        assert reference[k].dtype == proposed[k].dtype and torch.equal(reference[k], proposed[k]), k


def load_pair(parent_name: str, candidate_name: str) -> tuple[nn.Module, nn.Module, dict]:
    """Return original and alternate decoders in GPU inference precision and their FP32 digests."""
    if re.fullmatch(r"[0-9]{4}\+rgb[0-9]{4}", candidate_name):
        alpha, rgb = candidate_name.split("+rgb")
        parent, digest = frozen_owner(parent_name)
        trained, alpha_digest = frozen_owner(alpha)
        encoder_state(parent, trained)
        candidate, rgb_digest = replace_color(trained, rgb)
        weights = dict(opacity=alpha_digest, color=rgb_digest)
    elif candidate_name.startswith(("both", "gray")):
        assert re.fullmatch(r"(both|gray)[0-9]{4}", candidate_name)
        parent, digest = frozen_owner(parent_name)
        candidate, weights = replace_grayscale(
            parent, candidate_name[4:], candidate_name.startswith("both")
        )
    elif candidate_name.startswith("rgb"):
        assert re.fullmatch(r"rgb[0-9]{4}", candidate_name)
        parent, digest = frozen_owner(parent_name)
        candidate, weights = replace_color(parent, candidate_name[3:])
    else:
        parent, digest = original(parent_name)
        candidate, weights = original(candidate_name)
    encoder_state(parent, candidate)
    record = dict(
        teacher=parent_name,
        teacher_weights=digest,
        candidate=candidate_name,
        candidate_weights=weights,
        channels=parent.latent_channels,
        dtype="bf16",
        hff=None,
    )
    layout = dict(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    return parent.to(**layout), candidate.to(**layout), record


@torch.inference_mode()
def verify_inputs(parent: nn.Module, candidate: nn.Module, smoke: bool = False) -> int:
    """Compare every 128² held-out layer, plus nonuniform inputs at a second resolution."""
    images, _ = source(BENCHMARK_DATA_DIRECTORY / DATASET, smoke)
    checked = 0
    for start in range(0, len(images), 32):
        batch = (
            torch.from_numpy(images[start : start + 32]).cuda().permute(0, 3, 1, 2).float() / 255
        )
        first = parent.encode(batch)
        second = candidate.encode(batch)
        assert torch.equal(first, second)
        checked += len(first)
    random = torch.Generator(device="cuda").manual_seed(76540)
    views = torch.rand(4, 4, 256, 320, device="cuda", generator=random)
    views[0, 3] = 1
    views[1, 3] = 0
    context = parent.encode(views)
    assert torch.equal(context, candidate.encode(views))
    return checked + len(views)
