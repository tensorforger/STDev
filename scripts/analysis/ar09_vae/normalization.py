"""Locate which normalization layers drive the change in codes after localization."""

import argparse
import json
import sys
from collections.abc import Callable

import torch
from diffusers import AutoencoderKLFlux2
from torch import nn
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.vaes.kvae_image_model import KVAEImage

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from noise import load_images

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "normalization"


def models(name: str) -> tuple[nn.Module, nn.Module]:
    identifier = "0082" if name == "kvae" else "0074"
    source = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{identifier}.py")
    module = sys.modules[type(source).__module__]
    if name == "kvae":
        original = KVAEImage.from_directory(MODELS_DIRECTORY / "KVAE-2D-3.0")
        local = module.LocalKVAE(pretrained=True)
    else:
        original = AutoencoderKLFlux2.from_pretrained(
            MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae", local_files_only=True
        )
        local = module.LocalFlux(pretrained=True)
    for model in (original, local):
        model.eval().to(memory_format=torch.channels_last).requires_grad_(False)
    return original, local


class Gate(nn.Module):
    """Probe the first-order effect of restoring a single original normalization layer."""

    def __init__(self, fixed: nn.Module, original: nn.GroupNorm) -> None:
        super().__init__()
        self.fixed = fixed
        self.original = original
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Floating [B,C,H,W] features to mixed features of the same shape."""
        value = self.fixed(image)
        with torch.no_grad():
            direction = self.original(image) - value
        return value + self.gate * direction


def layers(original: nn.Module, local: nn.Module) -> dict[str, nn.Module]:
    norms = {}
    for name, layer in original.named_modules():
        if isinstance(layer, nn.GroupNorm):
            destination = name.replace(".group_norm", ".affine")
            assert type(local.get_submodule(destination)).__name__ == "ChannelAffine"
            norms[destination] = layer
    assert len(norms) == 52
    return norms


@torch.no_grad()
def target(original: nn.Module, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RGB [B,3,H,W] in [-1,1] to raw means [B,32,H/8,W/8] and raw decoded RGB."""
    if isinstance(original, KVAEImage):
        means = original.encode(data)
        return means, original.decode(means)
    means = original.quant_conv(original.encoder(data)).chunk(2, dim=1)[0]
    return means, original.decoder(original.post_quant_conv(means))


def rank(family: str) -> None:
    """Estimate per-layer sensitivity on 16 disjoint training crops."""
    original, local = models(family)
    gates = {}
    for name, layer in layers(original, local).items():
        gate = Gate(local.get_submodule(name), layer)
        local.set_submodule(name, gate)
        gates[name] = gate.gate
    images = load_images("4klsdb", 18, 256)[1:-1] * 2 - 1
    examples = []
    for frame in images.split(1):
        means, reference = target(original, frame)
        local.zero_grad(set_to_none=True)
        encoding = (local.posterior(frame)[0] - means).square().mean()
        decoding = (local.reconstruct(means) - reference).square().mean()
        (encoding.log() + decoding.log()).backward()
        examples.append(
            dict(
                encoding=float(encoding.detach()),
                decoding=float(decoding.detach()),
                scores={name: -float(gate.grad) for name, gate in gates.items()},
            )
        )
    summary = {}
    for side in ("encoder", "decoder"):
        keys = [key for key in gates if key.startswith(side + ".")]
        values = torch.tensor([[row["scores"][key] for key in keys] for row in examples])
        result = values.mean(0)
        print(family, side, "total", float(result.sum()), flush=True)
        for index in result.argsort(descending=True):
            summary[keys[index]] = float(result[index])
            print(
                keys[index],
                round(float(result[index]), 5),
                int((values[:, index] > 0).sum()),
                flush=True,
            )
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / f"{family}_sensitivities.json").write_text(
        json.dumps(dict(mean=summary, examples=examples), indent=2)
    )


class LocalMoments(nn.Module):
    """Shrink sliding first and second moments towards fixed training-set estimates."""

    def __init__(
        self, source: nn.GroupNorm, stats: torch.Tensor | None, radius: int, fraction: float
    ) -> None:
        """Original layer and optional calibration moments [2,G] for G groups."""
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach().clone())
        self.bias = nn.Parameter(source.bias.detach().clone())
        self.groups = source.num_groups
        self.eps = source.eps
        self.radius = radius
        self.fraction = fraction
        if stats is None:
            stats = torch.stack((torch.zeros(self.groups), torch.ones(self.groups)))
        self.register_buffer("prior", stats.reshape(1, 2 * self.groups, 1, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Floating [B,C,H,W] features to normalized values of matching shape and dtype."""
        grouped = features.movedim(1, -1).unflatten(-1, (self.groups, -1)).float()
        variance, center = torch.var_mean(grouped, dim=-1, correction=0)
        moments = torch.cat((center, variance + center.square()), dim=-1).movedim(-1, 1)
        radius = self.radius
        if radius:
            width = 2 * radius + 1
            moments = functional.avg_pool2d(
                moments, (1, width), 1, (0, radius), count_include_pad=False
            )
            moments = functional.avg_pool2d(
                moments, (width, 1), 1, (radius, 0), count_include_pad=False
            )
        mixed = torch.lerp(self.prior.float(), moments, self.fraction)
        center, square = mixed.movedim(1, -1).chunk(2, dim=-1)
        scale = (square - center.square()).clamp_min(0).add(self.eps).rsqrt()
        normalized = (grouped - center[..., None]) * scale[..., None]
        output = torch.addcmul(self.bias.float(), normalized.flatten(-2), self.weight.float())
        return output.movedim(-1, 1).to(features.dtype)


def check() -> None:
    torch.manual_seed(614)
    features = torch.randn((2, 32, 8, 7)).to(memory_format=torch.channels_last).requires_grad_()
    layer = nn.GroupNorm(4, 32)
    with torch.no_grad():
        layer.weight.normal_()
        layer.bias.normal_()
    center = torch.rand(4)
    variance = torch.rand(4) + 0.5
    stats = torch.stack((center, variance + center.square()))
    expected = (features.movedim(1, -1) - center.repeat_interleave(8)) * (
        variance + layer.eps
    ).rsqrt().repeat_interleave(8)
    expected = (layer.weight * expected + layer.bias).movedim(-1, 1)
    fixed = LocalMoments(layer, stats, 4, 0)(features)
    torch.testing.assert_close(fixed, expected)
    for radius in (0, 1, 4, 12):
        local = LocalMoments(layer, stats, radius, 1)
        result = local(features)
        assert result.is_contiguous(memory_format=torch.channels_last)
        rows = []
        for i in range(8):
            row = []
            for j in range(7):
                top, left = max(0, i - radius), max(0, j - radius)
                region = features[:, :, top : i + radius + 1, left : j + radius + 1]
                row.append(layer(region)[:, :, i - top, j - left])
            rows.append(torch.stack(row, -1))
        reference = torch.stack(rows, -2)
        delta = torch.randn_like(result)
        actual_gradients = torch.autograd.grad(result, (features, *local.parameters()), delta)
        ref_gradients = torch.autograd.grad(reference, (features, *layer.parameters()), delta)
        for actual, desired in zip(
            [result, *actual_gradients], [reference, *ref_gradients], strict=True
        ):
            torch.testing.assert_close(actual, desired, rtol=3e-5, atol=1e-5)
        print(radius, "forward and gradients", flush=True)


def read_stats(name: str) -> dict[str, torch.Tensor]:
    """Dictionary of original first and second moments [2,G] per normalizer."""
    path = (
        TRAINING_DATA_DIRECTORY
        / f"ar09_{name}_calibration"
        / ("moments.pt" if name == "kvae" else "moments_full.pt")
    )
    source = torch.load(path, map_location="cpu", weights_only=True)
    return {key.replace(".group_norm", ".affine"): value for key, value in source.items()}


@torch.inference_mode()
def evaluate(family: str) -> None:
    """Check selected local normalization layers on 17 new 256px crops."""
    base = json.loads((ROOT / f"{family}_sensitivities.json").read_text())["mean"]
    original, local = models(family)
    norms = layers(original, local)
    stats = read_stats(family)
    assert base.keys() == norms.keys() == stats.keys()
    fixed = {name: local.get_submodule(name) for name in norms}
    images = load_images("4klsdb", 35, 256)[1::2] * 2 - 1
    teacher = torch.cat([target(original, batch)[0] for batch in images.split(2)])
    scale = teacher.std((0, 2, 3), keepdim=True)
    del original
    strides = {}

    def stride_hook(name: str) -> Callable[[torch.nn.Module, tuple[torch.Tensor, ...]], None]:
        def observe(layer: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            """Count pixels per site of [B,C,H,W] features."""
            strides[name] = int(images.shape[-1] // inputs[0].shape[-1])

        return observe

    handles = [value.register_forward_pre_hook(stride_hook(key)) for key, value in fixed.items()]
    local.reconstruct(local.posterior(images[:1])[0])
    for handle in handles:
        handle.remove()
    output = {}
    for count, budget, fraction in [
        (0, 0, 0.0),
        (1, 64, 0.75),
        (2, 64, 0.75),
        (4, 64, 0.75),
        (2, 64, 0.25),
        (2, 128, 0.75),
        (2, 0, 0.75),
    ]:
        keys = []
        for side in ("encoder", "decoder"):
            keys += [key for key in base if key.startswith(side + ".")][:count]
        for name, value in fixed.items():
            local.set_submodule(name, value)
        setup = {key: budget // (count * strides[key]) for key in keys}
        for key, radius in setup.items():
            local.set_submodule(key, LocalMoments(norms[key], stats[key], radius, fraction))
        means = torch.cat([local.posterior(batch)[0] for batch in images.split(2)])
        recon = torch.cat([local.reconstruct(batch) for batch in means.split(2)])
        transferred = torch.cat([local.reconstruct(batch) for batch in teacher.split(2)])

        def psnr(prediction: torch.Tensor) -> float:
            """Decoded RGB [N,3,H,W] on [-1,1] scale to mean per-example PSNR in dB."""
            error = ((prediction.clamp(-1, 1) - images) * 0.5).square().mean((1, 2, 3))
            return float((-10 * error.log10()).mean())

        difference = (means - teacher) / scale
        tag = f"{count}_{budget}_{fraction}"
        values = dict(
            raw_mse=float((means - teacher).square().mean()),
            normalized_mse=float(difference.square().mean()),
            mean_mse=float(difference.mean((2, 3)).square().mean()),
            paired_psnr=psnr(recon),
            original_psnr=psnr(transferred),
        )
        print(family, tag, *(round(x, 5) for x in values.values()), flush=True)
        output[tag] = dict(setup=setup, **values)
        (ROOT / f"{family}_local.json").write_text(json.dumps(output, indent=2))


def main() -> None:
    options = argparse.ArgumentParser()
    options.add_argument("family", choices=("flux2", "kvae"))
    options.add_argument(
        "--check", action="store_true", help="Validate forward and backward on CPU and exit."
    )
    options.add_argument(
        "--cached", action="store_true", help="Reuse sensitivities for this family."
    )
    args = options.parse_args()
    check()
    if args.check:
        return
    if not args.cached:
        rank(args.family)
    evaluate(args.family)


if __name__ == "__main__":
    main()
