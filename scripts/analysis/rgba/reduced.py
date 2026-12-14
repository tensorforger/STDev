"""Cross-check the reduced loss with a full stochastic VAE forward and backward."""

import argparse
import re
import sys

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from interface import MixedCrops


def check(name: str, base: str) -> None:
    assert all(re.fullmatch(r"[0-9]{4}", n) for n in (name, base))
    root = RESEARCH_DIRECTORY / "ar10_rgba" / "runs"
    reduced_run = load_run(root / ("run_" + name + ".py"))
    module = sys.modules[type(reduced_run).__module__]
    run = load_run(root / ("run_" + base + ".py"))
    original = sys.modules[type(run).__module__]
    assert module.FROZEN and module.PREVIOUS == "0133" and module.SEED == original.SEED
    assert module.ALPHA_WEIGHT == original.ALPHA_WEIGHT == 1
    assert module.PERCEPTUAL == original.PERCEPTUAL == "none"
    assert module.KL_WEIGHT == original.KL_WEIGHT
    torch.manual_seed(module.SEED)
    torch.empty((), dtype=torch.int64).random_()
    full = original.TransparentKVAE(pretrained=True).eval()
    torch.manual_seed(module.SEED)
    torch.empty((), dtype=torch.int64).random_()
    reduced = module.TransparentKVAE(pretrained=True).eval()
    for key, value in full.alpha.state_dict().items():
        assert torch.equal(value, reduced.alpha.state_dict()[key]), key
    full.rgb.requires_grad_(False)
    full.rgb.load_state_dict(reduced.rgb.state_dict())
    with torch.no_grad():
        reduced.alpha.output[-1].weight.normal_(std=0.1)
        full.alpha.load_state_dict(reduced.alpha.state_dict())
    full.to(memory_format=torch.channels_last)
    reduced.to(memory_format=torch.channels_last)
    batch = (
        torch.from_numpy(next(iter(MixedCrops(0)))[0][:, :64, :64]).permute(0, 3, 1, 2).float()
        / 127.5
        - 1
    )
    noise = torch.randn((len(batch), full.latent_channels, 8, 8))

    def kl(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Mean and log variance [B,C,H,W] in raw coordinates to KL in 32-channel units."""
        return 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean((0, 2, 3)).sum() / 32

    mu, lv = full.posterior(batch)
    z = mu + noise * (lv * 0.5).exp()
    restored = full.reconstruct(z)
    total = (restored[:, 3:] - batch[:, 3:]).abs().mean() + original.KL_WEIGHT * kl(mu, lv)
    total.backward()
    means, logvar = reduced.alpha.encode(batch[:, 3:])
    approx = reduced.alpha.decode(means + noise[:, 32:] * (logvar * 0.5).exp())
    simple = (approx - batch[:, 3:]).abs().mean() + module.KL_WEIGHT * kl(means, logvar)
    simple.backward()
    with torch.no_grad():
        torch.testing.assert_close(mu, reduced.posterior(batch)[0], rtol=0, atol=1e-6)
        torch.testing.assert_close(restored, reduced.reconstruct(z), rtol=0, atol=1e-6)
        torch.testing.assert_close(approx, restored[:, 3:], rtol=0, atol=1e-6)
        gradients = dict(full.alpha.named_parameters())
        delta = 0
        for key, p in reduced.alpha.named_parameters():
            torch.testing.assert_close(p.grad, gradients[key].grad, atol=1e-7, rtol=1e-6)
            delta = max(delta, (p.grad - gradients[key].grad).abs().max().item())
        print(
            name,
            len(gradients),
            "initial side weights equal, output and gradient max",
            float((approx - restored[:, 3:]).abs().max()),
            delta,
        )


if __name__ == "__main__":
    torch.set_num_threads(5)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    check(args.candidate, args.reference)
