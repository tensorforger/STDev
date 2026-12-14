"""Estimate the size and direction of direct teacher gradients on random and trained VAE heads."""

import argparse
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch import nn
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import load_images, model_for

RUNS = RESEARCH_DIRECTORY / "ar09_vae" / "runs"
DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "gradients" / "scratch"


def source(name: str) -> ModuleType:
    run = load_run(RUNS / f"run_{name}.py")
    return sys.modules[type(run).__module__]


@torch.no_grad()
def targets(pixels: torch.Tensor) -> dict[str, torch.Tensor]:
    """CPU fp32 RGB [N,3,256,256] on [-1,1] to each teacher's raw [N,32,32,32] means."""
    result = {}
    for name in ("flux2", "kvae"):
        model = model_for(name, "cpu").model.eval().to(memory_format=torch.channels_last)
        chunks = []
        for image in pixels.split(4):
            output = model.encoder(image)
            if name == "flux2":
                output = model.quant_conv(output)
            chunks.append(output.chunk(2, dim=1)[0].float())
        latent = torch.cat(chunks, 0)
        assert tuple(latent.shape[1:]) == (32, 32, 32)
        result[name] = latent
        scale = latent.std((0, 2, 3))
        print(
            name,
            "RMS, min/median/max channel std",
            *(
                round(float(x), 4)
                for x in (latent.square().mean().sqrt(), scale.min(), scale.median(), scale.max())
            ),
            flush=True,
        )
        del model
    return result


def compare(gradient: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Equal-shaped fp32 gradients of loss terms to norm ratio and cosine."""
    a, b = gradient.detach().flatten(), reference.detach().flatten()
    scale = a.norm() / b.norm()
    angle = torch.nn.functional.cosine_similarity(a, b, dim=0)
    return dict(relative=float(scale), cosine=float(angle))


def evaluate(
    name: str, pixels: torch.Tensor, guides: dict[str, torch.Tensor], distance: nn.Module
) -> None:
    """Compare VGG and paired MSE on CPU training RGB [N,3,256,256] in [-1,1] with fp32 teacher codes [N,32,32,32]."""
    if name.startswith("random"):
        number = name.removeprefix("random")
        run = load_run(RUNS / f"run_{number}.py")
        torch.manual_seed(source(number).SEED)
        model = run.build().eval().to(memory_format=torch.channels_last)
    else:
        model = model_for(name, "cpu")
    model.requires_grad_(False)
    head = (
        model.quant_conv if hasattr(model, "quant_conv") else model.encoder[-1]
    ).weight.requires_grad_(True)
    generator = torch.Generator().manual_seed(411)
    objective = {
        gram: source(number).distance_vgg for gram, number in [(0.6, "0050"), (2.4, "0103")]
    }
    records = []
    for index, batch in enumerate(pixels.split(4)):
        mean, logvar = model.posterior(batch)
        eps = torch.randn(mean.shape, generator=generator)
        output = model.reconstruct(mean + eps * (logvar * 0.5).exp())
        kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
        losses = {}
        for gram, metric in objective.items():
            task = (
                (output - batch).abs().mean() + 0.25 * metric(distance, output, batch) + 0.0001 * kl
            )
            grad = torch.autograd.grad(task, (mean, head), retain_graph=True)
            losses[gram] = (float(task.detach()), grad)
        for teacher, target in guides.items():
            for n in (1, 4):
                guide = target[index * 4 : index * 4 + n]
                alignment = (mean[:n] - guide).square().mean()
                z, w = torch.autograd.grad(alignment, (mean, head), retain_graph=True)
                for gram, (value, (z_ref, w_ref)) in losses.items():
                    records.append(
                        dict(
                            batch=index,
                            teacher=teacher,
                            samples=n,
                            gram=gram,
                            task=value,
                            mse=float(alignment.detach()),
                            current_rms=float(mean.square().mean().detach().sqrt()),
                            latent=compare(z, z_ref),
                            projection=compare(w, w_ref),
                        )
                    )
        del output, mean, logvar, kl, task, alignment
    DESTINATION.mkdir(exist_ok=True, parents=True)
    (DESTINATION / f"{name}.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    for teacher in guides:
        for n in (1, 4):
            for gram in objective:
                group = [
                    r
                    for r in records
                    if r["teacher"] == teacher and r["samples"] == n and r["gram"] == gram
                ]
                fields = [[r[metric] for r in group] for metric in ("task", "mse", "current_rms")]
                fields.extend(
                    [
                        [r[key][metric] for r in group]
                        for key in ("latent", "projection")
                        for metric in ("relative", "cosine")
                    ]
                )
                print(
                    name,
                    teacher,
                    n,
                    gram,
                    *(round(float(np.median(v)), 4) for v in fields),
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    source("0050")
    pixels = (2 * load_images("4klsdb", 18, 256)[1:-1] - 1).contiguous(
        memory_format=torch.channels_last
    )
    guides = targets(pixels)
    perceptual = (
        _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    )
    print("model target count Gram task MSE latent_RMS relative_dz cosine_dz relative_dw cosine_dw")
    for name in args.models:
        evaluate(name, pixels, guides, perceptual)


if __name__ == "__main__":
    main()
