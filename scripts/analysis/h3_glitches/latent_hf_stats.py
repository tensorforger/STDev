"""High frequency (token level) energy of H3 latents and its correlation between same seed / different prompt generations."""

import sys

import torch
import torch.nn.functional as functional
from common import Path, load_latent


def high_frequency(latents: torch.Tensor) -> torch.Tensor:
    """
    args:
        latents: [1, 24, 1, h, w]
    returns:
        detail: [24, h, w], latents minus their 3x3 local mean (replicate padded)
    """
    image = latents[:, :, 0]
    blurred = functional.avg_pool2d(functional.pad(image, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return (image - blurred)[0]


def describe(name: str, latents: torch.Tensor) -> None:
    detail = high_frequency(latents)
    token_energy = detail.norm(dim=0)
    print(
        f"{name:28s} std {latents.std():.3f} hf_rms {detail.pow(2).mean().sqrt():.3f} "
        f"token_hf p50 {token_energy.median():.2f} p99.9 {token_energy.flatten().quantile(0.999):.2f} max {token_energy.max():.2f} "
        f"abs_max {latents.abs().max():.1f}"
    )


def main() -> None:
    directory = Path(sys.argv[1])
    for path in sorted(directory.glob("*.latent")):
        describe(path.stem.removesuffix("_00001_"), load_latent(path))
    for size in ("2048x2048", "1664x2496"):
        for seed in (11, 22, 33):
            first = high_frequency(load_latent(directory / f"long_{size}_s{seed}_00001_.latent"))
            second = high_frequency(load_latent(directory / f"short_{size}_s{seed}_00001_.latent"))
            other = high_frequency(load_latent(directory / f"short_{size}_s{11 if seed != 11 else 22}_00001_.latent"))
            correlation = functional.cosine_similarity(first.flatten(), second.flatten(), dim=0)
            control = functional.cosine_similarity(first.flatten(), other.flatten(), dim=0)
            print(
                f"hf correlation {size} seed {seed}: same seed other prompt {correlation:.3f}, other seed other prompt {control:.3f}"
            )


if __name__ == "__main__":
    main()
