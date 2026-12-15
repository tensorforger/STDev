"""Numerical checks for paired patch FID, Gaussian response and frozen translator fits."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).parent))
from by_class import distance
from fit_covariance import centered, coefficients, covariance_gap, projections
from fit_target_readout import COUNT, TRAIN, project, solve
from match_spread import differences, fit, metrics
from paired_fid import Distribution, score


def weighted_score(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    """Reference score from a direct nonsymmetric eigensolve with fixed covariance correction."""

    def moments(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = images.reshape(-1, images.shape[-1])
        probabilities = np.repeat(weights / images.shape[1], images.shape[1])
        mean = probabilities @ rows
        centered = rows - mean
        covariance = (
            centered.T @ (probabilities[:, None] * centered) * (len(rows) / (len(rows) - 1))
        )
        return mean, covariance

    x, left = moments(a)
    y, right = moments(b)
    squared_distance = np.sum((x - y) ** 2)
    return float(
        squared_distance
        + np.trace(left + right)
        - 2 * np.sum(np.sqrt(np.linalg.eigvals(left @ right)).real)
    )


def check_fid() -> None:
    random = np.random.default_rng(128)
    for count, patches, dimensions in ((44, 2, 6), (120, 16, 24), (12, 4, 36)):
        a = random.normal(size=(count, patches, dimensions))
        b = 0.75 * a + 0.45 * random.normal(size=(count, patches, dimensions))
        real = Distribution.from_samples(a)
        fake = Distribution.from_samples(b)
        x, gradient = score(real, fake)
        y, reverse = score(fake, real)
        z, null = score(real, real)
        np.testing.assert_allclose(z, 0, atol=1e-10)
        np.testing.assert_allclose(null, 0, atol=1e-10)
        np.testing.assert_allclose(x, y, atol=1e-10)
        np.testing.assert_allclose(x, distance(a, b), atol=1e-10)
        np.testing.assert_allclose(gradient, reverse, atol=1e-10)
        weights = np.full(count, 1 / count)
        reference = weighted_score(a, b, weights)
        np.testing.assert_allclose(x, reference, atol=1e-10)
        delta = 1e-6
        numeric = []
        for index in range(count):
            change = np.eye(1, count, index).ravel() - weights
            above = weighted_score(a, b, weights + delta * change)
            below = weighted_score(a, b, weights - delta * change)
            numeric.append((above - below) / (2 * delta))
        np.testing.assert_allclose(gradient, numeric, atol=1e-6)
        print(
            "FID",
            count,
            patches,
            dimensions,
            "maximum derivative error",
            np.max(np.abs(gradient - numeric)),
        )


def check_small_classes() -> None:
    """Verify the class distance when features outnumber the available patches."""
    random = np.random.default_rng(42)
    a, b = random.normal(size=(2, 5, 4, 50))
    np.testing.assert_allclose(distance(a, a), 0.0, atol=1e-10)
    np.testing.assert_allclose(distance(a, b), distance(b, a), atol=1e-10)
    np.testing.assert_allclose(distance(a, a + 0.5), 12.5, atol=1e-10)
    both = distance(np.concatenate([a, a], -1), np.concatenate([b, b], -1))
    np.testing.assert_allclose(both, 2 * distance(a, b), atol=1e-10)
    print("Within-class distances passed with singular covariance matrices")


def check_projection() -> None:
    torch.manual_seed(47)
    noise = torch.randn((10, 2, 32, 12, 12))
    bias = torch.randn_like(noise[:, :1])
    student = 0.45 * noise + bias
    teacher = 0.72 * noise + 2 * bias
    weight = fit(student, teacher, noise)
    torch.testing.assert_close(weight.squeeze(), 0.27 * torch.eye(32), atol=2e-6, rtol=0)
    changed = student + functional.conv2d(noise.flatten(0, 1), weight).unflatten(0, (10, 2))
    torch.testing.assert_close(differences(changed), differences(teacher), atol=2e-6, rtol=0)
    weights = torch.randn(32, 32, 1, 1) * 0.1
    teacher = functional.conv2d(noise.flatten(0, 1), weights).unflatten(0, (10, 2))
    weight = fit(student, teacher, noise)
    changed = student + functional.conv2d(noise.flatten(0, 1), weight).unflatten(0, (10, 2))
    result = metrics(changed, teacher)
    assert result["covariance_error"] < 1e-6
    print("Noise projection", result["covariance_error"])


def check_target_readout() -> None:
    """Test channel order, intercepts, held-out scores and zero initial noise on synthetic targets."""
    torch.manual_seed(121)
    scale = torch.rand(1, 32, 1, 1) + 0.1
    for calls in (1, 2):
        features = torch.randn(COUNT, 32 * calls, 6, 6)
        noise = torch.randn_like(features[:, :32])
        for method in ("scalar", "diagonal", "dense", "spatial"):
            if method == "scalar":
                target = features.unflatten(1, (calls, 32)).mean(1)
            elif method == "diagonal":
                channels = torch.rand(1, 32 * calls, 1, 1)
                target = (features * channels).unflatten(1, (calls, 32)).sum(1) + 0.1
            else:
                side = 3 if method == "spatial" else 1
                matrix = torch.randn(32, 32 * calls, side, side) / (32 * calls * side**2) ** 0.5
                target = project(features, matrix, torch.randn(32))
            weight, bias, result = solve(features, target, scale, method)
            assert weight[:, :32].count_nonzero() == 0
            output = project(torch.cat((noise, features), dim=1), weight, bias)
            errors = (output - target)[TRAIN:]
            np.testing.assert_allclose(
                result["raw_mse"], (errors * scale).square().mean().item(), atol=1e-8
            )
            assert result["normalized_mse"] < 5e-5
            shifted = target.clone()
            shifted[TRAIN:] += 1
            repeated, intercept, validation = solve(features, shifted, scale, method)
            torch.testing.assert_close(weight, repeated, rtol=0, atol=0)
            torch.testing.assert_close(bias, intercept, rtol=0, atol=0)
            assert validation["normalized_mse"] > 0.9
    print("Deterministic readouts passed on one and two calls")


def check_covariance() -> None:
    """Verify the constrained fit, its analytic minimum error and its interpolation."""
    torch.manual_seed(1276)
    for dimensions in (1, 7, 32):
        x = torch.randn(32, dimensions, 8, 8) * 0.6 - 0.3
        weight = torch.randn(dimensions, dimensions, 1, 1) / dimensions**0.5
        y = functional.conv2d(x, weight, torch.randn(dimensions))
        exact = projections(x, y)
        for strength in (0.0, 0.5, 1.0):
            output = functional.conv2d(x, *coefficients(exact, strength))
            torch.testing.assert_close(output, y, atol=2e-6, rtol=2e-6)
        y = y + torch.randn_like(y) * 0.5
        maps = projections(x, y)
        low, middle, high = [
            functional.conv2d(x, *coefficients(maps, strength)) for strength in (0.0, 0.5, 1.0)
        ]
        torch.testing.assert_close(middle, (low + high) / 2)
        assert covariance_gap(high, y) < 1e-6
        assert covariance_gap(low, y) > covariance_gap(middle, y) > covariance_gap(high, y)
        assert (low - y).norm() < (middle - y).norm() < (high - y).norm()
        features, _ = centered(x)
        target, _ = centered(y)
        orthogonal = torch.linalg.qr(features, mode="reduced").Q
        singular = torch.linalg.svdvals(orthogonal.T @ target @ target.T)
        minimum = 2 * (target.square().sum() - singular.sum())
        torch.testing.assert_close(
            (high.double() - y).square().sum(), minimum, rtol=1e-6, atol=1e-6
        )
    print("Linear and covariance-matched heads passed")


if __name__ == "__main__":
    check_fid()
    check_small_classes()
    check_projection()
    check_target_readout()
    check_covariance()
