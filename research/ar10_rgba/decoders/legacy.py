"""Reuse a measured AR09 decoder only on a verified frozen 0133 color branch."""

import argparse
import copy
import hashlib
import re
import sys
from pathlib import Path

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY, research_run_directory

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
PREVIOUS = RESEARCH_DIRECTORY / "ar09_vae"
sys.path.insert(0, str(PHASE))
from interface import LocalKVAE


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_copy(reference: nn.Module, other: nn.Module) -> None:
    """Require identical named FP32 weights and buffers before reducing inference precision."""
    a, b = reference.state_dict(), other.state_dict()
    assert a and a.keys() == b.keys()
    for key, value in a.items():
        assert value.dtype == b[key].dtype and torch.equal(value, b[key]), key


def previous_weights(name: str) -> Path:
    assert re.fullmatch(r"[0-9]{4}", name)
    return research_run_directory("ar09_vae", "run_" + name) / "checkpoints" / "model.pt"


def rgb_model(name: str) -> tuple[nn.Module, str]:
    """Build the exact saved student with the AR09 run's own interface in isolation."""
    path = previous_weights(name)
    old_path = sys.path.copy()
    active = sys.modules.pop("interface", None)
    duplicate = sys.modules.pop("run_" + name, None)
    try:
        sys.path.insert(0, str(PREVIOUS))
        with torch.random.fork_rng(devices=[]):
            experiment = load_run(PREVIOUS / "runs" / f"run_{name}.py")
            model = experiment.build().eval().requires_grad_(False)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
    finally:
        sys.path[:] = old_path
        sys.modules.pop("interface", None)
        sys.modules.pop("run_" + name, None)
        if active is not None:
            sys.modules["interface"] = active
        if duplicate is not None:
            sys.modules["run_" + name] = duplicate
    return model, hash_file(path)


def frozen_owner(name: str) -> tuple[nn.Module, str]:
    """Verify the complete 0133 color branch and the independent opacity decoder."""
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    assert config.SPLIT and config.PREVIOUS == "0133" and config.FROZEN
    assert config.ENCODER_FLOW in ("read", "none") and config.DECODER_FLOW == "none"
    path = experiment.directory() / "checkpoints" / "model.pt"
    owner = experiment.build().eval().requires_grad_(False)
    owner.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
    assert callable(getattr(owner.alpha, "decode", None))
    reference, _ = rgb_model("0133")
    verified_copy(reference, owner.rgb)
    return owner, hash_file(path)


def replace_color(owner: nn.Module, name: str) -> tuple[nn.Module, str]:
    """Substitute only the RGB decoder while keeping the original joint encoder and alpha path."""
    assert owner.separate and isinstance(owner.rgb, LocalKVAE)
    student, digest = rgb_model(name)
    verified_copy(owner.rgb.encoder, student.encoder)
    result = copy.deepcopy(owner)
    result.rgb.decoder = student.decoder
    verified_copy(result.rgb.encoder, owner.rgb.encoder)
    verified_copy(result.alpha, owner.alpha)
    return result, digest


def replace_grayscale(owner: nn.Module, name: str, both: bool) -> tuple[nn.Module, str]:
    """Reuse an AR09 decoder on the exact original grayscale encoder, optionally also on RGB."""
    assert owner.separate and owner.latent_channels == 64
    verified_copy(owner.rgb, owner.alpha)
    student, digest = rgb_model(name)
    verified_copy(owner.rgb.encoder, student.encoder)
    result = copy.deepcopy(owner)
    result.alpha.decoder = student.decoder
    if both:
        result.rgb.decoder = student.decoder
    else:
        verified_copy(result.rgb, owner.rgb)
    verified_copy(result.rgb.encoder, owner.rgb.encoder)
    verified_copy(result.alpha.encoder, owner.alpha.encoder)
    return result, digest


@torch.inference_mode()
def exercise(names: list[str], owner: str | None, dual: bool = False) -> None:
    """Test CPU FP32 agreement for opaque and nonuniform RGB inputs and perturbed codes."""
    torch.set_num_threads(6)
    torch.manual_seed(10123)
    model, _ = rgb_model("0133")
    if owner:
        parent, _ = frozen_owner(owner)
        rgb = parent.rgb
    else:
        rgb = LocalKVAE().eval().requires_grad_(False)
        rgb.load_state_dict(model.state_dict())
    verified_copy(model, rgb)
    images = torch.rand(2, 4, 128, 192).contiguous(memory_format=torch.channels_last)
    images[0, 3] = 1
    rgb = rgb.to(memory_format=torch.channels_last)
    means, logvar = rgb.posterior(
        images[:, :3].contiguous(memory_format=torch.channels_last) * 2 - 1
    )
    if owner:
        parent = parent.to(memory_format=torch.channels_last)
        target = parent.encode(images)
        assert torch.equal(target[:, :32, 0], means)
        extra = (target + torch.randn_like(target) * 0.1)[:, 32:]
    z = means + torch.randn_like(means) * 0.1
    for name in names:
        source, digest = rgb_model(name)
        verified_copy(source.encoder, rgb.encoder)
        source = source.to(memory_format=torch.channels_last)
        a, b = source.posterior(
            (images[:, :3] * 2 - 1).contiguous(memory_format=torch.channels_last)
        )
        torch.testing.assert_close(a, means, rtol=0, atol=0)
        torch.testing.assert_close(b, logvar, rtol=0, atol=0)
        expected = (source.reconstruct(z) + 1) / 2
        if owner:
            candidate, _ = replace_color(parent, name)
            candidate = candidate.to(memory_format=torch.channels_last)
            assert torch.equal(candidate.encode(images), target)
            combined = torch.cat((z.unsqueeze(2), extra), 1)
            result = candidate.decode(combined)
            assert torch.equal(result[:, 3:], parent.decode(combined)[:, 3:])
            values = result[:, :3]
        else:
            deployment = copy.deepcopy(rgb)
            deployment.decoder = source.decoder
            values = (deployment.reconstruct(z) + 1) / 2
        torch.testing.assert_close(expected, values, rtol=0, atol=1e-5)
        if dual:
            assert owner and extra.size(1) == 32
            gray = (
                source.reconstruct(extra.squeeze(2).contiguous(memory_format=torch.channels_last))
                .float()
                .mean(1, keepdim=True)
            )
            for both in (False, True):
                paired, reported = replace_grayscale(parent, name, both)
                assert reported == digest
                paired = paired.to(memory_format=torch.channels_last)
                assert torch.equal(paired.encode(images), target)
                expected_color = expected if both else parent.decode(combined)[:, :3]
                actual = paired.decode(combined)
                torch.testing.assert_close(actual[:, :3], expected_color, rtol=0, atol=1e-5)
                torch.testing.assert_close(actual[:, 3:], (gray + 1) * 0.5, rtol=0, atol=1e-5)
                if both:
                    assert paired.alpha.decoder is paired.rgb.decoder
                print(
                    name,
                    "both" if both else "gray",
                    "opacity max delta",
                    float((actual[:, 3:] - (gray + 1) * 0.5).abs().max()),
                    flush=True,
                )
        print(
            name, digest[:12], "RGB max delta", float((expected - values).abs().max()), flush=True
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=["0133", "0168", "0154", "0170"])
    parser.add_argument("--owner")
    parser.add_argument("--dual", action="store_true")
    args = parser.parse_args()
    exercise(args.names, args.owner, args.dual)


if __name__ == "__main__":
    main()
