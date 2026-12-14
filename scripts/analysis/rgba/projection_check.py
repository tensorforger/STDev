"""Audit opacity projections, trainable posterior heads and the exact fixed RGB path."""

import argparse
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch import nn

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from interface import MixedCrops
from structure import module


def check_distribution(config: ModuleType) -> None:
    """Verify that changing the opaque share preserves the common data positions."""
    seed, batch, opaque = config.SEED, config.BATCH, config.OPAQUE
    kept = np.array([*range(opaque), 2, 3])
    stream = iter(config.LayerCrops(seed, batch, opaque, config.HIDDEN_RANDOM))
    reference = iter(MixedCrops(seed, batch, 2, config.HIDDEN_RANDOM))
    extra = iter(MixedCrops(seed + 2471, 2 - opaque, 0, config.HIDDEN_RANDOM))
    varied = 0
    for _ in range(16):
        data, flags = next(stream)
        before, labels = next(reference)
        addition, trusted = next(extra)
        np.testing.assert_array_equal(data[kept], before[kept])
        np.testing.assert_array_equal(flags[kept], labels[kept])
        np.testing.assert_array_equal(data[opaque:2], addition)
        np.testing.assert_array_equal(flags[opaque:2], trusted)
        varied += int(np.any(data[opaque:2, ..., 3] != 255))
    assert varied >= 12
    assert len(config.digest(torch.zeros((opaque, 32, 3, 5)))) == 64


def audit(name: str, prototype: bool) -> None:
    assert bool(re.fullmatch(r"[a-z_]+", name)) == prototype
    config = module(name)
    if hasattr(config, "LayerCrops"):
        check_distribution(config)
    torch.manual_seed(config.SEED)
    assert config.FROZEN and config.PROJECTION and config.SPLIT
    model = config.TransparentKVAE(pretrained=True).eval().to(memory_format=torch.channels_last)
    assert not any(
        isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.InstanceNorm2d)) for m in model.modules()
    )
    assert all(p.requires_grad for p in model.alpha.parameters()) and not any(
        p.requires_grad for p in model.rgb.parameters()
    )
    for original, copy in (
        (model.rgb.encoder, model.alpha.encoder[0]),
        (model.rgb.decoder, model.alpha.decoder[1]),
    ):
        for key, value in original.state_dict().items():
            assert torch.equal(value, copy.state_dict()[key]), key
    curve = getattr(config, "CURVE", None)
    if curve:
        samples = torch.linspace(-1, 1, 100001)
        mapped = config.to_gray(samples)
        assert mapped.diff().min() >= 0 and mapped[0] == -1 and mapped[-1] == 1
        torch.testing.assert_close(samples, config.to_alpha(mapped), rtol=0, atol=6e-7)
        byte = torch.arange(256, dtype=torch.float32)
        transformed = config.to_gray((byte / 127.5 - 1).bfloat16())
        assert transformed.dtype == torch.bfloat16
        assert transformed.float().unique().numel() == len(byte)
        returned = (config.to_alpha(transformed) + 1) * 127.5
        torch.testing.assert_close(byte, returned.round(), atol=0, rtol=0)
    size = config.EXTRA
    if config.BASIS == "raw":
        reference = torch.load(
            TRAINING_DATA_DIRECTORY / "ar10_gray_0133" / "basis.pt",
            weights_only=True,
            map_location="cpu",
        )["raw"]
        lift = reference["basis"][:size].T
    else:
        reference = torch.load(
            TRAINING_DATA_DIRECTORY / "ar10_gray_sensitivity_0133" / "basis.pt",
            weights_only=True,
            map_location="cpu",
        )["metric"][config.BASIS]
        lift = reference["ranks"][str(size)]["lift"]
    rotation = reference["basis"][:size]
    torch.testing.assert_close(rotation @ lift, torch.eye(size), atol=1e-5, rtol=1e-5)
    crops = next(iter(MixedCrops(0)))[0]
    x = (
        torch.from_numpy(crops[[0, 2, 3], 64:128, 64:192].copy()).permute(0, 3, 1, 2).float()
        / 127.5
        - 1
    )
    with torch.no_grad():
        gray = config.to_gray(x[:, 3:]) if curve else x[:, 3:]
        channel_input = gray.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        prior = model.rgb.encoder(channel_input)
        mu, log = prior.chunk(2, dim=1)
        expected_mean = torch.einsum("kc,bchw->bkhw", rotation, mu)
        expected_log = (
            torch.einsum("kc,bchw->bkhw", rotation.square(), log)
            + reference["bias_correction"][None, :size, None, None]
        )
        z, v = model.posterior(x)
        assert z.shape == v.shape == (3, 32 + size, 8, 16)
        rgb = model.rgb.posterior(x[:, :3].contiguous(memory_format=torch.channels_last))
        assert torch.equal(z[:, :32], rgb[0]) and torch.equal(v[:, :32], rgb[1])
        torch.testing.assert_close(z[:, 32:], expected_mean, atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(v[:, 32:], expected_log.clamp(-18, 2), atol=5e-5, rtol=1e-5)
        expanded = torch.einsum("ck,bkhw->bchw", lift, z[:, 32:]).contiguous(
            memory_format=torch.channels_last
        )
        if getattr(config, "LOCAL_LIFT", False):
            kernel = torch.load(
                TRAINING_DATA_DIRECTORY / "ar10_gray_spatial_0133" / "basis.pt",
                weights_only=True,
                map_location="cpu",
            )["ranks"][config.BASIS][str(size)]["kernel"]
            plane = torch.nn.functional.pad(z[:, 32:], (1, 1, 1, 1), mode="replicate")
            patches = plane.unfold(2, 3, 1).unfold(3, 3, 1)
            expanded = torch.einsum("ckmn,bkhwmn->bchw", kernel, patches).contiguous(
                memory_format=torch.channels_last
            )
            torch.testing.assert_close(
                torch.einsum("kc,bchw->bkhw", rotation, expanded), z[:, 32:], atol=5e-5, rtol=1e-5
            )
        plain = model.rgb.reconstruct(expanded).mean(1, keepdim=True)
        reference_alpha = config.to_alpha(plain) if curve else plain
        output = model.reconstruct(z)
        assert torch.equal(
            output[:, :3],
            model.rgb.reconstruct(z[:, :32].contiguous(memory_format=torch.channels_last)),
        )
        maximum = float((output[:, 3:] - reference_alpha).abs().max())
        assert maximum < 0.0005
        fresh = config.TransparentKVAE()
        fresh.load_state_dict(model.state_dict(), strict=True)
        del fresh
    basis = model.alpha.encoder[1].mean.linear.weight.detach().clone()
    if hasattr(config, "MEAN_WEIGHT"):
        assert config.MEAN_WEIGHT > 0
        anchor = config.grayscale_prior(model.rgb, x[:, 3:], basis)
        assert not anchor.requires_grad
        torch.testing.assert_close(anchor, expected_mean, atol=3e-5, rtol=1e-5)
    projections = list(model.alpha.encoder[1].parameters()) + list(
        model.alpha.decoder[0].parameters()
    )
    trainable = list(model.alpha.parameters())
    optimizer = torch.optim.AdamW(projections, lr=0.0001, weight_decay=0.01)
    gradients = []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        mu, log = model.alpha.encode(x[:, 3:])
        sample = mu + torch.randn_like(mu) * (0.5 * log).exp()
        decoded = model.alpha.gray(sample) if curve else model.alpha.decode(sample)
        target = gray
        if hasattr(config, "ENDPOINT_MARGIN"):
            target = torch.where(
                target.abs() == 1, target * (1 + 2 * config.ENDPOINT_MARGIN / 255), target
            )
        loss = (decoded - target).abs().mean() + config.KL_WEIGHT * (
            mu.square() + log.exp() - 1 - log
        ).mean() * size / 64
        if hasattr(config, "MEAN_WEIGHT"):
            target = config.grayscale_prior(model.rgb, x[:, 3:], basis)
            assert torch.equal(target, anchor)
            alignment = (mu - target).square().mean()
            if gradients:
                assert float(alignment.detach()) > 1e-9
            loss = loss + config.MEAN_WEIGHT * alignment
        loss.backward()
        assert all(p.grad is None for p in model.rgb.parameters())
        assert all(p.grad is not None and p.grad.isfinite().all() for p in trainable)
        gradients.append(sum(int(bool(p.grad.count_nonzero())) for p in projections))
        optimizer.step()
    assert gradients[1] == len(projections)
    record = dict(
        name=name,
        prototype=prototype,
        extra=size,
        curve=curve,
        basis=config.BASIS,
        nonlinear=config.NONLINEAR,
        initial_error=maximum,
        projection_tensors=len(projections),
        nonzero=gradients,
        projection_parameters=sum(p.numel() for p in projections),
        original=sum(p.numel() for p in trainable) - sum(p.numel() for p in projections),
    )
    assert record["original"] == 85568323
    print(record, flush=True)
    directory = (
        DEV_DIRECTORY / "ar10_rgba" / "prototype_maps"
        if prototype
        else ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "projection_check"
    )
    directory.mkdir(exist_ok=True, parents=True)
    (directory / (name + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--prototype", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(9)
    for name in args.names:
        audit(name, args.prototype)


if __name__ == "__main__":
    main()
