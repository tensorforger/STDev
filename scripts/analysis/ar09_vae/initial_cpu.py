"""Measure the joint localization cost and semantic transfer before fine-tuning."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
from common import NUM_TRAIN, TRAIN, VALIDATION, cache_file, labels, pixels, unpack
from latent_probe import pooled
from noise import load_images

DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "initial_cpu"


def initialized() -> torch.nn.Module:
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0044.py")
    implementation = sys.modules[type(run).__module__]
    return implementation.LocalFlux(pretrained=True).eval().to(memory_format=torch.channels_last)


@torch.no_grad()
def transfer(name: str, model: torch.nn.Module) -> dict:
    """Apply the frozen FLUX.2 class probe to the same 500 images using a local encoder."""
    values = torch.load(cache_file("flux2"), weights_only=True, map_location="cpu", mmap=True)
    reference = AutoencoderKLFlux2.from_pretrained(
        MODELS_DIRECTORY / "FLUX.2-small-decoder", local_files_only=True
    )
    center = reference.bn.running_mean.view(1, 32, 2, 2).repeat(1, 1, 8, 8)
    scale = (
        (reference.bn.running_var + reference.config.batch_norm_eps)
        .sqrt()
        .view(1, 32, 2, 2)
        .repeat(1, 1, 8, 8)
    )
    del reference
    train = pooled(unpack(values["train"][:NUM_TRAIN].float()))
    deviation, average = torch.std_mean(train, 0)
    design = (train - average) / deviation
    one_hot = functional.one_hot(labels(TRAIN), 10).double()
    bias = one_hot.mean(0)
    fit = torch.linalg.solve(
        design.T @ design + len(train) * 0.01 * torch.eye(train.shape[1], dtype=torch.float64),
        design.T @ (one_hot - bias),
    )
    classes = labels(VALIDATION)
    generator = torch.Generator().manual_seed(420)
    indices = []
    for category in range(10):
        pool = torch.where(classes == category)[0]
        indices.append(pool[torch.randperm(len(pool), generator=generator)[:50]])
    chosen = torch.cat(indices)
    target = classes[chosen]
    images = (
        torch.from_numpy(np.array(pixels(VALIDATION)[0][chosen.numpy()], copy=True))
        .permute(0, 3, 1, 2)
        .float()
        / 127.5
        - 1
    )
    means = torch.cat([model.posterior(chunk)[0] for chunk in images.split(4)])
    original = (values["validation"][chosen] - values["center"]) / values["deviation"]
    transformed = ((means - center) / scale - values["center"]) / values["deviation"]

    def accuracy(samples: torch.Tensor) -> float:
        """500 standardized [N,32,16,16] samples to mean class accuracy."""
        embedding = pooled(samples.bfloat16().float())
        scores = ((embedding - average) / deviation) @ fit + bias
        return float((scores.argmax(1) == target).double().mean())

    result = dict(
        original=accuracy(original),
        local=accuracy(transformed),
        delta_rms=float((transformed - original).square().mean().sqrt()),
        cosine=float(
            functional.cosine_similarity(original.flatten(), transformed.flatten(), dim=0)
        ),
    )
    (DESTINATION / f"transfer_{name}.json").write_text(json.dumps(result, indent=2))
    print(name, result, flush=True)
    return result


@torch.no_grad()
def costs() -> None:
    model = (
        AutoencoderKLFlux2.from_pretrained(
            MODELS_DIRECTORY / "FLUX.2-small-decoder", local_files_only=True
        )
        .eval()
        .to(memory_format=torch.channels_last)
    )
    images = load_images("4klsdb", 18, 256)[1:-1]
    reference = None
    outputs = {}
    for window in (None, 8, 16, 4):
        if window == 8:
            model = initialized()
        if window is not None:
            for side in (model.encoder, model.decoder):
                side.mid_block.attentions[0].window = window

        def generate(latents: torch.Tensor) -> torch.Tensor:
            """[N,32,32,32] raw means to [N,3,256,256] RGB on [0,1]."""
            return torch.cat(
                [
                    (model.decoder(model.post_quant_conv(code)) * 0.5 + 0.5).clamp(0, 1)
                    for code in latents.split(2)
                ]
            )

        means, logvar = torch.cat(
            [model.quant_conv(model.encoder(x * 2 - 1)) for x in images.split(2)]
        ).chunk(2, 1)
        if reference is None:
            reference = means
        std = reference.std((0, 2, 3), keepdim=True)
        posterior = (0.5 * logvar).exp()
        recon = generate(means)
        torch.manual_seed(9)
        noise = torch.randn_like(means)
        sample = generate(means + posterior * noise)
        corrupt = generate(means + 0.1 * noise * std)

        def psnr(x: torch.Tensor, y: torch.Tensor) -> float:
            """Mean PSNR over [N,3,H,W] RGB pairs in 0..1."""
            return float((-10 * (x - y).square().mean((1, 2, 3)).log10()).mean())

        name = "official" if window is None else str(window)
        outputs[name] = dict(
            mean=psnr(images, recon),
            posterior=psnr(images, sample),
            noise=psnr(recon, corrupt),
            bias=float((images - recon).mean((2, 3)).abs().mean() * 255),
            delta_rms=float(((means - reference) / std).square().mean().sqrt()),
            median_std=float((posterior / std).median()),
            kl=float(0.5 * (means.square() + logvar.exp() - logvar - 1).mean()),
        )
        print(name, outputs[name], flush=True)
    (DESTINATION / "costs.json").write_text(json.dumps(outputs, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer", nargs="+")
    args = parser.parse_args()
    DESTINATION.mkdir(exist_ok=True, parents=True)
    if args.transfer:
        for name in args.transfer:
            if name == "initial":
                model = initialized()
            else:
                run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
                model = run.build().eval().to(memory_format=torch.channels_last)
                model.load_state_dict(
                    torch.load(
                        run.directory() / "checkpoints" / "model.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                )
            transfer(name, model)
    else:
        costs()


if __name__ == "__main__":
    main()
