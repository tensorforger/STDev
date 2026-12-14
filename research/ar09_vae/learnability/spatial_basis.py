"""Change the relative weight of smooth and rapidly varying latent channels without changing the VAE."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import NUM_TRAIN, SAMPLES, TRAIN, VIEWS, cache_file, pack, unpack, write_json
from prepare import weights_digest

MODES = ("smooth", "rough")
BASIS = TRAIN / "spatial_basis"


def moments(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed standardized [N,64,128] tokens to [32] means and [32,32] signal and difference covariance."""
    count = len(tokens) * 256
    edges = len(tokens) * 2 * 15 * 16
    first = torch.zeros(32, dtype=torch.float64)
    second = torch.zeros((32, 32), dtype=torch.float64)
    gradients = torch.zeros_like(second)
    for batch in tokens.split(512):
        maps = unpack(batch).movedim(1, -1).double()
        rows = maps.reshape(-1, 32)
        first += rows.sum(0)
        second += rows.T @ rows
        for axis in (1, 2):
            steps = maps.diff(dim=axis).reshape(-1, 32)
            gradients += steps.T @ steps
    center = first / count
    return center, second / count - torch.outer(center, center), gradients / edges


def fit(
    covariance: torch.Tensor, difference: torch.Tensor
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Two [32,32] moments to matched transforms on column vectors and ascending spatial energies."""
    scale, rotation = torch.linalg.eigh(covariance)
    assert scale.min() > 1e-6
    white = rotation * scale.rsqrt()
    values, directions = torch.linalg.eigh(white.T @ difference @ white)
    basis = (white @ directions).T
    signs = basis.gather(1, basis.abs().argmax(1, keepdim=True)).sign()
    basis = basis * signs
    identity = torch.eye(32, dtype=basis.dtype)
    torch.testing.assert_close(basis @ covariance @ basis.T, identity, atol=1e-9, rtol=0)
    torch.testing.assert_close(basis @ difference @ basis.T, torch.diag(values), atol=1e-9, rtol=0)
    rotation = torch.ones((1, 1), dtype=basis.dtype)
    while len(rotation) < 16:
        rotation = torch.kron(rotation, basis.new_tensor([[1, 1], [1, -1]]))
    smooth = rotation @ basis[:16] / 4
    rough = rotation @ basis[16:] / 4
    result = {}
    expected = identity + 0.8 * identity.roll(16, dims=1)
    for mode, (primary, secondary) in zip(MODES, ((smooth, rough), (rough, smooth)), strict=True):
        change = torch.cat((3 * primary + secondary, 3 * primary - secondary)) / 10**0.5
        torch.testing.assert_close(change @ covariance @ change.T, expected, rtol=0, atol=1e-9)
        result[mode] = change
    return result, values


def mix(maps: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply a fixed [32,32] matrix independently to each [N,32,16,16] grid in fp32."""
    return (maps.movedim(1, -1).float() @ matrix.float().T).movedim(-1, 1)


def apply_tokens(tokens: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """Repack [N,64,128] standardized bf16 inputs with a pointwise [32,32] transform."""
    return pack(mix(unpack(tokens), transform)).to(tokens.dtype)


def verify(
    validation: torch.Tensor,
    transform: torch.Tensor,
    inverse: torch.Tensor,
) -> dict:
    """Check recovery of [3925,32,16,16] standardized validation maps before and after rounding."""
    energy = torch.zeros(3, dtype=torch.float64)
    for batch in validation.split(256):
        transformed = mix(batch, transform)
        decoded = mix(transformed, inverse)
        rounded = unpack(apply_tokens(pack(batch).bfloat16(), transform)).float()
        compressed = mix(rounded, inverse)
        energy += torch.stack(
            [
                (decoded - batch).square().sum(),
                (compressed - batch).square().sum(),
                (batch.bfloat16().float() - batch).square().sum(),
            ]
        ).double()
    values = (energy / validation.numel()).sqrt()
    assert values[0] < 2e-6
    return dict(
        inverse_rms=float(values[0]),
        rounded_rms=float(values[1]),
        native_rounded_rms=float(values[2]),
    )


def validate(name: str, data: dict) -> None:
    assert data["vae"] == name and data["weights_sha256"] == weights_digest(name)
    assert (
        data["dataset_sha256"] == hashlib.sha256((TRAIN / "manifest.json").read_bytes()).hexdigest()
    )
    assert (
        data["train"].shape == (VIEWS * NUM_TRAIN, 64, 128)
        and data["train"].dtype == torch.bfloat16
    )
    assert data["validation"].shape == (SAMPLES, 32, 16, 16)


def prepare(name: str) -> None:
    data = torch.load(cache_file(name), weights_only=True, map_location="cpu", mmap=True)
    validate(name, data)
    center, covariance, difference = moments(data["train"])
    deviation = covariance.diag().sqrt()
    assert center.abs().max() < 0.001 and (deviation - 1).abs().max() < 0.001
    transforms, values = fit(covariance, difference)
    validation = (data["validation"] - data["center"]) / data["deviation"]
    results = dict(
        vae=name,
        weights=data["weights_sha256"],
        dataset=data["dataset_sha256"],
        maximum_center_error=float(center.abs().max()),
        maximum_deviation_error=float((deviation - 1).abs().max()),
        energies=values.tolist(),
    )
    for mode, transform in {"native": torch.eye(32, dtype=values.dtype), **transforms}.items():
        inverse = torch.linalg.inv(transform)
        variance = transform @ covariance @ transform.T
        gradient = transform @ difference @ transform.T
        test = verify(validation, transform, inverse)
        test.update(
            rank=float(variance.trace().square() / variance.square().sum()),
            difference=float(gradient.trace() / variance.trace()),
            center=float((transform @ center).abs().max()),
            condition=float(torch.linalg.cond(transform)),
            noise_rms=float(inverse.square().sum().sqrt() / 32**0.5),
        )
        print(name, mode, {key: round(v, 7) for key, v in test.items()}, flush=True)
        results[mode] = dict(**test, transform=transform.tolist(), inverse=inverse.tolist())
    assert results["smooth"]["difference"] < results["rough"]["difference"]
    write_json(BASIS / f"{name}.json", results)


def check() -> None:
    """Check row orientation, sample order and gradient ordering on known anisotropic synthetic features."""
    generator = torch.Generator().manual_seed(416)
    signal = torch.randn((192, 16, 1, 1), generator=generator)
    fields = torch.randn((192, 32, 16, 16), generator=generator)
    fields[:, :16] = (signal + 0.1 * fields[:, :16]) / 1.01**0.5
    fields = fields * torch.linspace(0.5, 2, 32)[None, :, None, None]
    tokens = pack(fields)
    mean, variance, steps = moments(tokens)
    rows = fields.double().movedim(1, -1).reshape(-1, 32)
    torch.testing.assert_close(mean, rows.mean(0))
    torch.testing.assert_close(variance, torch.cov(rows.T, correction=0))
    changes, values = fit(variance, steps)
    assert values[:16].max() < 0.04 and values[16:].min() > 1.9
    for mode, transform in changes.items():
        matrix = transform.float()
        batch = apply_tokens(tokens, matrix)
        reconstructed = unpack(apply_tokens(batch, torch.linalg.inv(matrix)))
        torch.testing.assert_close(fields, reconstructed, rtol=1e-5, atol=1e-5)
        mu, covariance, delta = moments(batch)
        torch.testing.assert_close(mu, transform @ mean, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(
            covariance, transform @ variance @ transform.T, rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(delta, transform @ steps @ transform.T, rtol=1e-6, atol=1e-6)
        if mode == "smooth":
            assert delta.diag().mean() < 0.3
        else:
            assert delta.diag().mean() > 1.7
        print("Validated", mode, round(float(delta.diag().mean()), 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    for model in args.models:
        prepare(model)
