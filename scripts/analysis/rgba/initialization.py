"""Audit opaque RGB preservation and the computational dependency of each branch before training."""

import argparse
import json
import sys

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE))
from interface import LocalKVAE, MixedCrops


def maxima(delta: torch.Tensor) -> float:
    """Maximum absolute value of a finite floating tensor of any shape."""
    assert delta.isfinite().all()
    return float(delta.abs().max())


def audit(name: str, device: str) -> dict:
    """Verify local initialization, input invariance and initially reachable gradients."""
    torch.manual_seed(9940)
    example = next(iter(MixedCrops(0)))
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    module = sys.modules[type(experiment).__module__]
    model = module.TransparentKVAE(pretrained=True).eval()
    model.to(device=device, memory_format=torch.channels_last)
    original = sum(p.numel() for p in model.parameters() if id(p) in model.original)
    assert original == 85568323
    assert not any(
        isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.InstanceNorm2d)) for m in model.modules()
    )
    sample = (
        torch.from_numpy(example[0][[0, 2], :64, :128].copy()).permute(0, 3, 1, 2).to(device)
        / 127.5
        - 1
    )
    source = LocalKVAE(pretrained=not module.PREVIOUS)
    if module.PREVIOUS:
        from stdev.paths import research_run_directory

        source.load_state_dict(
            torch.load(
                research_run_directory("ar09_vae", "run_" + module.PREVIOUS)
                / "checkpoints"
                / "model.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
    source.to(device=device, memory_format=torch.channels_last)
    with torch.no_grad():
        rgb = sample[:, :3].contiguous(memory_format=torch.channels_last)
        target, logvar = source.posterior(rgb)
        expected = source.reconstruct(target)
        means, variances = model.posterior(sample)
        output = model.reconstruct(means)
        assert tuple(means.shape) == (2, model.latent_channels, 8, 16)
        expected_alpha = (
            module.smooth_opacity(module.coarse_opacity(sample[:, 3:]))
            if hasattr(module, "coarse_opacity")
            else torch.ones_like(sample[:, 3:])
        )
        assert (expected_alpha[0] == 1.0).all()
        comparison = dict(
            encoder=maxima(means[:, :32] - target),
            logvar=maxima(variances[:, :32] - logvar),
            decoder=maxima(output[:, :3] - expected),
            alpha=maxima(output[:, 3:] - expected_alpha),
        )
        assert max(comparison.values()) < 0.0001, comparison
        if model.separate:
            nn.init.normal_(model.alpha.output[-1].weight, std=0.05)
            for block in [*model.alpha.encode_links, *model.alpha.decode_links]:
                for parameter in block.parameters():
                    nn.init.normal_(parameter, std=0.01)
    diagnostic = {}
    if model.separate:
        pixels = sample.detach().requires_grad_(True)
        latent = model.posterior(pixels)[0]
        codes = latent.detach().requires_grad_(True)
        decoded = model.reconstruct(codes)
        for phase, values, inputs, flow in [
            ("encoder", latent, pixels, module.ENCODER_FLOW),
            ("decoder", decoded, codes, module.DECODER_FLOW),
        ]:
            split = 32 if phase == "encoder" else 3
            threshold = 3 if phase == "encoder" else 32
            through_color = torch.autograd.grad(
                values[:, :split].square().sum(), inputs, retain_graph=True
            )[0]
            through_alpha = torch.autograd.grad(values[:, split:].square().sum(), inputs)[0]
            read = maxima(through_alpha[:, :threshold])
            write = maxima(through_color[:, threshold:])
            assert (read > 0) == (flow in ("read", "both"))
            assert (write > 0) == (flow in ("write", "both"))
            diagnostic[phase] = dict(color_to_alpha=read, alpha_to_color=write)
    return dict(
        name=name,
        parameters=sum(p.numel() for p in model.parameters()),
        channels=model.latent_channels,
        initial=comparison,
        dependency=diagnostic,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(6)
    for name in args.models:
        record = audit(name, args.device)
        target = (
            ANALYSIS_OUTPUTS_DIRECTORY
            / "rgba"
            / "initialization"
            / (name + "_" + args.device + ".json")
        )
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(json.dumps(record, indent=2))
        print(record, flush=True)


if __name__ == "__main__":
    main()
