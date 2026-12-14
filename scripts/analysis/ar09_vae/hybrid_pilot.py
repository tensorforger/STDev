"""Small CPU sanity test for mixing local pretrained and random components. Discard all weights."""

import argparse
import sys
import time

import numpy as np
import torch
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.benchmark.run_files import load_run
from stdev.paths import DEV_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae"))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from noise import load_images, model_for

BASE = RESEARCH_DIRECTORY / "ar09_vae" / "runs"
DIRECTORY = DEV_DIRECTORY / "ar09_vae"
SAMPLE = DIRECTORY / "hybrid_inputs.pt"
LAST = 96


def prepare() -> None:
    count = LAST * 2 + 16
    excluded = [24680, 26573, 28922, 33187, 34421, 42983, 49510]
    size = count + 2
    indices = np.linspace(0, 49690, size).round().astype(int)[1:-1]
    assert len(indices) == count and not np.isin(indices, excluded).any()
    pixels = (2 * load_images("4klsdb", size, 128)[1:-1] - 1).contiguous(
        memory_format=torch.channels_last
    )

    model = model_for("flux2", "cpu").model.eval().to(memory_format=torch.channels_last)
    del model.decoder
    with torch.inference_mode():
        teacher = torch.cat(
            [model.quant_conv(model.encoder(x)).chunk(2, dim=1)[0].clone() for x in pixels.split(4)]
        )
    assert teacher.shape == (count, 32, 16, 16)
    SAMPLE.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(images=pixels, teacher=teacher), SAMPLE)
    print("prepared", teacher.shape, flush=True)


class MixedPair(torch.nn.Module):
    """Reuse the two parent implementations after discarding the unused halves."""

    def __init__(self, front: torch.nn.Module, back: torch.nn.Module) -> None:
        super().__init__()
        del front.decoder, back.encoder
        if hasattr(front, "post_quant_conv"):
            del front.post_quant_conv
        if hasattr(back, "quant_conv"):
            del back.quant_conv
        self.encoder = front
        self.decoder = back

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RGB [N,3,H,W] on [-1,1] to raw means and log variances [N,32,H/8,W/8]."""
        return self.encoder.posterior(image)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [N,32,h,w] codes to unclamped [N,3,8h,8w] RGB centered around zero."""
        return self.decoder.reconstruct(latents)


def check(name: str) -> None:
    start = time.monotonic()
    stage = load_run(BASE / "run_0104.py")
    flux = sys.modules[type(stage).__module__]
    window = load_run(BASE / "run_0123.py")
    points = torch.load(SAMPLE, weights_only=True, map_location="cpu")
    pixels = points["images"]
    teacher = points["teacher"]
    torch.manual_seed(0)
    if name == "flux":
        model = flux.LocalFlux(pretrained=True)
    elif name == "wit":
        model = window.build()
    else:
        reference = flux.LocalFlux(pretrained=True)
        torch.manual_seed(0)
        scratch = window.build()
        if name == "encoder":
            model = MixedPair(reference, scratch)
        else:
            assert name == "decoder"
            model = MixedPair(scratch, reference)
    model.to(memory_format=torch.channels_last)
    pretrained = []
    fresh = []
    for key, value in model.named_parameters():
        if name == "flux" or key.startswith((name + ".", "quant_conv.", "post_quant_conv.")):
            pretrained.append(value)
        else:
            fresh.append(value)
    print(name, sum(p.numel() for p in pretrained), sum(p.numel() for p in fresh), flush=True)
    perceptual = (
        _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    )
    groups = [dict(params=pretrained, lr=0.0), dict(params=fresh, lr=0.0)]
    optim = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    torch.manual_seed(3000)
    indices = torch.randperm(LAST * 2)
    for i in range(LAST + 1):
        if i in (0, 8, 32, 64, LAST):
            with torch.no_grad():
                decoded = []
                codes = []
                for x in pixels[-16:].split(4):
                    mean, logvar = model.posterior(x)
                    codes.append(mean)
                    decoded.append(model.reconstruct(mean))
                error = (torch.cat(decoded).clamp(-1, 1) - pixels[-16:]) / 2
                psnr = (-10 * error.square().mean((1, 2, 3)).log10()).mean()
                align = (torch.cat(codes) - teacher[-16:]).square().mean()
                print(
                    name,
                    i,
                    round(time.monotonic() - start, 1),
                    round(float(psnr), 4),
                    round(float(align), 5),
                    flush=True,
                )
        if i == LAST:
            break
        optim.param_groups[0]["lr"] = 5e-6 * min(1, (i // 8 + 1) * 8 / 160)
        optim.param_groups[1]["lr"] = 3e-4 * min(1, (i // 8 + 1) * 8 / 400)
        optim.zero_grad(set_to_none=True)
        observation = indices[2 * i : 2 * i + 2]
        x = pixels[observation]
        mean, logvar = model.posterior(x)
        latent = mean + torch.randn_like(mean) * (logvar * 0.5).exp()
        kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
        y = model.reconstruct(latent)
        align = (mean - teacher[observation]).square().mean()
        cost = (
            (x - y).abs().mean()
            + 0.25 * flux.distance_vgg(perceptual, y, x)
            + 1.0e-4 * kl
            + 0.02 * align
        )
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        if i == 0:
            no_grad = [
                key
                for key, v in model.named_parameters()
                if v.grad is None or v.grad.abs().max().item() == 0
            ]
            print("No gradient", no_grad, flush=True)
            assert not no_grad
        optim.step()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "modes", nargs="+", choices=("prepare", "encoder", "decoder", "wit", "flux")
    )
    args = parser.parse_args()
    assert not torch.cuda.is_available(), "Run this diagnostic with CUDA_VISIBLE_DEVICES disabled"
    for mode in args.modes:
        if mode == "prepare":
            prepare()
        else:
            check(mode)


if __name__ == "__main__":
    main()
