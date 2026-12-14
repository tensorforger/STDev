"""Audit original encoder and RGB weights, local support and gradient isolation in opacity students."""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "decoders"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "alpha"))
from decoder import from_state
from legacy import verified_copy
from pair import encoder_state, original
from structure import module


def audit(name: str, prototype: bool) -> None:
    assert bool(re.fullmatch(r"[a-z_]+", name)) == prototype
    config = module(name)
    torch.manual_seed(config.SEED)
    if prototype:
        setup = module(config.TEACHER)
        parent = setup.TransparentKVAE(pretrained=True).eval().requires_grad_(False)
        digest = None
    else:
        parent, digest = original(config.TEACHER)
        assert digest == config.HASH
    student = config.TransparentKVAE()
    frozen = {
        key: t for key, t in parent.state_dict().items() if not key.startswith("alpha.decoder.")
    }
    missing, extra = student.load_state_dict(frozen, strict=False)
    assert not extra and set(missing) == {
        key for key in student.state_dict() if key.startswith("alpha.decoder.")
    }
    assert set(frozen) == {key for key, p in student.named_parameters() if not p.requires_grad}
    encoder_state(parent, student)
    verified_copy(parent.rgb, student.rgb)
    student.eval().to(memory_format=torch.channels_last)
    parent.to(memory_format=torch.channels_last)
    assert not any(
        isinstance(m, (nn.GroupNorm, nn.InstanceNorm2d, nn.BatchNorm2d)) for m in student.modules()
    )
    with torch.no_grad():
        batch = torch.rand(3, 4, 64, 128)
        batch[0, 3] = 1
        batch[1, 3] = 0
        z = parent.encode(batch)
        x = student.encode(batch)
        assert torch.equal(z, x)
        clean = parent.decode(z)
        restored = student.decode(z)
        assert torch.equal(clean[:, :3], restored[:, :3])
        assert restored.isfinite().all() and clean.shape == restored.shape
        if getattr(config, "SHIFTED", False):
            raw = z[:, 32:, 0]
            offset = student.alpha.origin(raw)
            shifted = raw - offset
            assert not bool(shifted[0].count_nonzero())
            assert torch.equal((student.alpha.decode_shifted(shifted) + 1) * 0.5, restored[:, 3:])
            if config.ZERO_PRESERVING:
                assert bool((restored[0, 3:] == 1).all())
                assert bool((student.alpha.decode_shifted(torch.zeros_like(raw)) == 1).all())
                direct = from_state(config, student.state_dict()).to(
                    memory_format=torch.channels_last
                )
                rendered = direct.decode(shifted.unsqueeze(2))
                torch.testing.assert_close(rendered, restored[:, 3:].clamp(0, 1), atol=0, rtol=0)
                region = direct.decode_region(shifted.unsqueeze(2), 1, 3, 5, 6)
                assert torch.equal(region, rendered[:, :, 8:48, 24:72])
                probe = torch.zeros(3, config.EXTRA, 1, 9, 17)
                probe[1].normal_()
                assert bool((direct.decode(probe)[::2] == 1).all())
        changed = z.clone()
        changed[:, :32].neg_()
        assert torch.equal(student.decode(changed)[:, 3:], restored[:, 3:])
        changed = z.clone()
        changed[:, 32:].neg_()
        assert torch.equal(student.decode(changed)[:, :3], restored[:, :3])
        side = torch.randn(1, config.EXTRA, 88, 96)
        reference = student.alpha.decode(side)
        side[:, :, 2:6, 2:6].neg_()
        alternative = student.alpha.decode(side)
        distant = float((reference[:, :, -64:, -64:] - alternative[:, :, -64:, -64:]).abs().max())
        assert distant == 0 and not torch.equal(reference, alternative)
        assert reference.shape == (1, 1, 704, 768)
    loss = (student.alpha.decode(z[:, 32:, 0]) - clean[:, 3:] * 2 + 1).abs().mean()
    loss.backward()
    gradients = []
    for key, p in student.named_parameters():
        if p.requires_grad:
            assert (
                key.startswith("alpha.decoder.") and p.grad is not None and p.grad.isfinite().all()
            )
            gradients.append(float(p.grad.norm()))
        else:
            assert p.grad is None
    assert gradients and min(gradients) > 0
    record = dict(
        name=name,
        teacher=config.TEACHER,
        weights=digest,
        prototype=prototype,
        parameters=sum(p.numel() for p in student.alpha.decoder.parameters()),
        loss=float(loss.detach()),
        trainable=len(gradients),
        min_grad=min(gradients),
        distant=distant,
    )
    destination = (
        DEV_DIRECTORY / "ar10_rgba" / "initial_students"
        if prototype
        else ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "decoder_initialization"
    )
    destination.mkdir(exist_ok=True, parents=True)
    (destination / (name + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False))
    print(record, flush=True)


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
