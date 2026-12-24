"""Training-only comparisons of texture energy, normalized VGG features and patch critics."""

import torch
from torch import Tensor, nn
from torch.nn import functional
from torchmetrics.functional.image.lpips import _LPIPS, _normalize_tensor

from stdev.pipelines.vae.decoder import LocalNorm
from stdev.pipelines.vae.loss import distance_vgg


def energy(image: Tensor) -> Tensor:
    """Summarize signed RGB [B,3,H,W] by oriented log wavelet energies [B,9,H/16,W/16]."""
    level = 0.25 * (image[:, :1] + 2 * image[:, 1:2] + image[:, 2:3])
    scales = []
    for size in (8, 4, 2):
        top_left, top_right, bottom_left, bottom_right = functional.pixel_unshuffle(level, 2).chunk(
            4, 1
        )
        horizontal = top_left + bottom_left - top_right - bottom_right
        vertical = top_left + top_right - bottom_left - bottom_right
        diagonal = top_left - top_right - bottom_left + bottom_right
        coefficients = torch.cat((horizontal, vertical, diagonal), 1) * 0.5
        power = functional.avg_pool2d(coefficients.square(), size)
        scales.append((power + 0.0001).log())
        level = 0.25 * (top_left + top_right + bottom_left + bottom_right)
    return torch.cat(scales, 1)


def patch_critic() -> nn.Module:
    """The four-level AR9 PatchGAN discriminator."""
    layers = []
    previous = 3
    for width in (48, 96, 192, 256):
        layers.append(nn.Conv2d(previous, width, 4, stride=2, padding=1))
        if previous != 3:
            layers.append(LocalNorm(width))
        layers.append(nn.LeakyReLU(0.2))
        previous = width
    return nn.Sequential(*layers, nn.Conv2d(previous, 1, 3, padding=1))


def feature_critics() -> nn.ModuleList:
    """Patchwise hinge heads on the fixed perceptual network, separate at each resolution."""
    return nn.ModuleList(
        nn.Sequential(
            nn.Conv2d(channels, 64, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 96, 4, stride=2, padding=1),
            LocalNorm(96),
            nn.LeakyReLU(0.2),
            nn.Conv2d(96, 128, 4, stride=2, padding=1),
            LocalNorm(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 3, padding=1),
        )
        for channels in (128, 256, 512)
    )


def adversarial(module: nn.Module, generated: Tensor, actual: Tensor) -> tuple[Tensor, Tensor]:
    """Patchwise linear generator and hinge discriminator losses on matched [B,C,h,w] features."""
    module.requires_grad_(False)
    generator = -module(generated).float().mean()
    module.requires_grad_(True)
    real, fake = module(torch.cat((actual.detach(), generated.detach()))).float().chunk(2)
    hinge = 0.5 * (functional.relu(1 - real).mean() + functional.relu(1 + fake).mean())
    return generator, hinge


class Objective(nn.Module):
    """Image reconstruction with selectable distributional and frequency terms."""

    def __init__(self, options: dict, gram: float) -> None:
        super().__init__()
        self.gram = gram
        self.kind = options.get("critic", "none")
        self.band = options.get("band", 0.0)
        self.quantile = options.get("quantile", 0.0)
        self.perceptual = _LPIPS(net="vgg").eval().requires_grad_(False)
        self.critic = None
        if self.kind == "features":
            self.critic = feature_critics()
        elif self.kind == "patch":
            self.critic = patch_critic()
        elif self.kind != "none":
            raise ValueError(self.kind)
        if self.quantile:
            for i, channels in enumerate((64, 128, 256)):
                kernel = torch.randn(32, channels, 1, 1)
                self.register_buffer(f"projection_{i}", functional.normalize(kernel, dim=1))

    def sorted_error(self, i: int, generated: Tensor, reference: Tensor) -> Tensor:
        """Compare projected empirical quantiles of two unit-normalized maps [B,C,h,w]."""
        kernel = getattr(self, f"projection_{i}")
        stride = max(1, generated.shape[-1] // 32)
        values = torch.cat(
            (generated[:, :, ::stride, ::stride], reference[:, :, ::stride, ::stride])
        )
        projected = functional.conv2d(values, kernel).flatten(2)
        result, target = projected.sort(-1).values.float().chunk(2)
        return (result - target).abs().mean() * generated.shape[1] ** 0.5

    def features(self, result: Tensor, image: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return LPIPS+Gram, sorted feature loss and two critic losses on [B,3,H,W] signed RGB."""
        net = self.perceptual
        predicted, target = net.scaling_layer(result), net.scaling_layer(image)
        scalar = result.new_zeros((), dtype=torch.float32)
        distance, sliced, generator, discriminator = scalar, scalar, scalar, scalar
        for i in range(5):
            transform = getattr(net.net, f"slice{i + 1}")
            predicted = transform(predicted)
            target = transform(target)
            source = _normalize_tensor(predicted)
            reference = _normalize_tensor(target)
            distance = distance + net.lins[i]((source - reference).square()).float().mean()
            if i < 3:
                generated, real = source.flatten(2), reference.flatten(2)
                difference = (
                    (generated @ generated.transpose(1, 2)).float()
                    - (real @ real.transpose(1, 2)).float()
                ) / real.shape[-1]
                distance = (
                    distance + self.gram * (difference.square().sum((1, 2)) + 1e-10).sqrt().mean()
                )
                if self.quantile:
                    sliced = sliced + self.sorted_error(i, source, reference)
            if self.kind == "features" and i in (1, 2, 3):
                scale = source.shape[1] ** 0.5
                gen, disc = adversarial(self.critic[i - 1], source * scale, reference * scale)
                generator = generator + gen / 3
                discriminator = discriminator + disc / 3
        return distance, sliced, generator, discriminator

    def forward(
        self, result: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return perceptual, generator, critic, band and quantile scalar losses on signed RGB [B,3,H,W]."""
        zero = image.new_zeros(())
        if self.kind == "features" or self.quantile:
            distance, quantile, generator, discriminator = self.features(result, image)
        else:
            distance = distance_vgg(self.perceptual, result, image, gram=self.gram)
            quantile, generator, discriminator = zero, zero, zero
        if self.kind == "patch":
            generator, discriminator = adversarial(self.critic, result, image)
        band = (energy(result) - energy(image)).abs().mean() if self.band else zero
        return distance, generator, discriminator, band, quantile
