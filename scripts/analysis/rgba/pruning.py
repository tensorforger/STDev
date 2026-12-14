"""Validate grayscale pruning against explicit projection into and out of the parent network."""

import argparse
import hashlib
import json
import re
import sys

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    research_run_directory,
)

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))
from interface import DecoderSpatialNorm2D, LocalKVAE, MixedCrops

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "pruning"


def difference(x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Relative and absolute numerical errors for two equal-shaped floating tensors."""
    assert x.shape == y.shape
    d = x.detach().double() - y.detach().double()
    assert d.isfinite().all()
    return dict(maximum=float(d.abs().max()), rms=float(d.square().mean().sqrt()))


def verify(name: str) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    assert config.FROZEN and config.PREVIOUS == "0133" and config.SPLIT
    assert config.ENCODER_FLOW == config.DECODER_FLOW == "none"
    k = config.EXTRA
    torch.manual_seed(config.SEED)
    pixels = next(iter(MixedCrops(0)))[0]
    x = (
        torch.from_numpy(pixels[[0, 2, 3], 64:128, 64:192].copy()).permute(0, 3, 1, 2).float()
        / 127.5
        - 1
    )
    model = config.TransparentKVAE(pretrained=True).eval().to(memory_format=torch.channels_last)
    assert not any(
        isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.InstanceNorm2d)) for m in model.modules()
    )
    assert not any(p.requires_grad for p in model.rgb.parameters())
    assert all(p.requires_grad for p in model.alpha.parameters())
    path = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    base = LocalKVAE().eval().to(memory_format=torch.channels_last)
    base.load_state_dict(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
    for key, v in base.state_dict().items():
        assert torch.equal(model.rgb.state_dict()[key], v)
    choice = getattr(config, "BASIS", "raw")
    mode = "ar10_gray_0133" if choice == "raw" else "ar10_gray_sensitivity_0133"
    file = TRAINING_DATA_DIRECTORY / mode / "basis.pt"
    basis = torch.load(file, weights_only=True, map_location="cpu")
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == basis["weights"]
    if choice == "raw":
        rotation = torch.eye(32) if k == 32 else basis["raw"]["basis"][:k]
        inverse = rotation
    else:
        section = basis["metric"][choice]
        rotation = section["basis"][:k]
        inverse = section["ranks"][str(k)]["lift"].T
    torch.testing.assert_close(rotation @ inverse.T, torch.eye(k), atol=1e-5, rtol=1e-5)
    projected = getattr(config, "PROJECTION", False)
    decoder = model.alpha.decoder[1] if projected else model.alpha.decoder
    encoder = model.alpha.encoder[0] if projected else model.alpha.encoder
    internal = 32 if projected else k
    modulation = [m for m in decoder.modules() if isinstance(m, DecoderSpatialNorm2D)]
    assert len(modulation) == 25 and all(
        m.conv_y.in_channels == m.conv_b.in_channels == internal for m in modulation
    )
    assert decoder.conv_in.in_channels == internal and encoder.conv_out.out_channels == 2 * internal
    if projected:
        for copy, original in ((encoder, base.encoder), (decoder, base.decoder)):
            assert copy.state_dict().keys() == original.state_dict().keys()
            for key, weights in copy.state_dict().items():
                assert torch.equal(weights, original.state_dict()[key]), key
        direct = load_run(PHASE / "runs" / f"run_{ {8: '0031', 16: '0030', 4: '0032'}[k] }.py")
        alternative = (
            sys.modules[type(direct).__module__]
            .AlphaCodec(pretrained=True)
            .eval()
            .to(memory_format=torch.channels_last)
        )
        with torch.no_grad():
            code, v = model.alpha.encode(x[:, 3:])
            other, w = alternative.encode(x[:, 3:])
            e_mean = difference(code, other)
            e_log = difference(v, w)
            e_alpha = difference(model.alpha.decode(code), alternative.decode(other))
            assert max(a["maximum"] for a in (e_mean, e_log, e_alpha)) < 0.002
        del alternative
    with torch.no_grad():
        gray = x[:, 3:].expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        mean, raw = base.encoder(gray).chunk(2, dim=1)
        expected = torch.einsum("oc,bchw->bohw", rotation, mean)
        exact_var = torch.einsum("oc,bchw->bohw", rotation.square(), raw.clamp(-18, 2).exp()).log()
        z, v = model.posterior(x)
        assert z.shape == v.shape == (3, 32 + k, 8, 16)
        original = base.posterior(x[:, :3].contiguous(memory_format=torch.channels_last))
        assert torch.equal(z[:, :32], original[0]) and torch.equal(v[:, :32], original[1])
        a = difference(z[:, 32:], expected)
        b = difference(v[:, 32:], exact_var)
        assert a["maximum"] < 0.001
        expanded = torch.einsum("oc,bohw->bchw", inverse, z[:, 32:]).contiguous(
            memory_format=torch.channels_last
        )
        expected_alpha = base.reconstruct(expanded).float().mean(1, keepdim=True)
        output = model.reconstruct(z)
        assert torch.equal(
            output[:, :3], base.reconstruct(z[:, :32].contiguous(memory_format=torch.channels_last))
        )
        c = difference(output[:, 3:], expected_alpha)
        assert c["maximum"] < 0.005
        alternate = x.clone()
        alternate[:, :, ::2, ::2].neg_()
        assert torch.equal(
            model.posterior(torch.cat((alternate[:, :3], x[:, 3:]), 1))[0][:, 32:], z[:, 32:]
        )
        assert torch.equal(
            model.posterior(torch.cat((x[:, :3], alternate[:, 3:]), 1))[0][:, :32], z[:, :32]
        )
        other = torch.randn_like(z)
        assert torch.equal(
            model.reconstruct(torch.cat((other[:, :32], z[:, 32:]), 1))[:, 3:], output[:, 3:]
        )
        assert torch.equal(
            model.reconstruct(torch.cat((z[:, :32], other[:, 32:]), 1))[:, :3], output[:, :3]
        )
    means, logvar = model.alpha.encode(x[:, 3:])
    sample = means + (0.5 * logvar).exp() * torch.randn_like(means)
    error = (model.alpha.decode(sample) - x[:, 3:]).abs().mean()
    kl = 0.5 * (means.square() + logvar.exp() - logvar - 1).mean((0, 2, 3)).sum() / 32
    (error + config.KL_WEIGHT * kl).backward()
    grads = [p.grad for p in model.alpha.parameters()]
    assert all(g is not None and g.isfinite().all() for g in grads)
    assert all(p.grad is None for p in model.rgb.parameters())
    report = dict(
        name=name,
        width=k,
        mean=a,
        log_variance=b,
        opacity=c,
        kl=float(kl.detach()),
        sample_error=float(error.detach()),
        parameters=sum(p.numel() for p in model.alpha.parameters()),
        nonzero=sum(bool(g.count_nonzero()) for g in grads),
        total=len(grads),
    )
    if projected:
        report["direct"] = dict(mean=e_mean, log_variance=e_log, alpha=e_alpha)
        report["inner_unchanged"] = True
        extra = [
            (key, float(p.grad.norm()))
            for key, p in model.alpha.named_parameters()
            if key.startswith(("encoder.1.", "decoder.0."))
        ]
        assert all(value > 0 or ".residual.0." in key for key, value in extra)
        assert all(value > 0 for key, value in extra if ".residual.2." in key)
        report["maps"] = extra
    print(report, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (name + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(7)
    for name in args.models:
        verify(name)


if __name__ == "__main__":
    main()
