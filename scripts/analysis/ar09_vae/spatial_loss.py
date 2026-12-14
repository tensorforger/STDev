"""Test a teacher-free penalty on spatial variation of standardized latent directions."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from subspace_pilot import BATCH, INPUTS, model_for, write_json

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "spatial_loss"
RIDGE = 0.001


def moments(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw posterior means [B,32,H,W] to centered covariance and second moment of first differences."""
    rows = codes.movedim(1, -1)
    flat = rows.reshape(-1, 32)
    centered = flat - flat.mean(0, keepdim=True)
    total = centered.T @ centered / len(flat)
    horizontal = rows.diff(dim=2).reshape(-1, 32)
    vertical = rows.diff(dim=1).reshape(-1, 32)
    steps = (horizontal.T @ horizontal + vertical.T @ vertical) / (len(horizontal) + len(vertical))
    return total, steps


def objective(codes: torch.Tensor, ridge: float = RIDGE) -> torch.Tensor:
    """Scalar spatial variation across all standardized modes of [B,32,H,W] posterior means."""
    signal, steps = moments(codes)
    scale = (signal.diagonal().mean() * ridge).clamp_min(1e-10)
    regularizer = torch.eye(32, device=codes.device, dtype=codes.dtype) * scale
    solution = torch.linalg.solve_ex(
        signal + regularizer, steps + 2 * regularizer, check_errors=False
    )[0]
    return solution.diagonal().mean()


@torch.no_grad()
def diagnostic(model: torch.nn.Module, images: torch.Tensor) -> dict:
    """Summarize [192,3,128,128] held-out crops on [-1,1], with no sampled latents."""
    codes = torch.cat([model.posterior(x)[0] for x in images.split(8)])
    signal, steps = moments(codes.double())
    scale = signal.diag().clamp_min(1e-15).rsqrt()
    normalized = scale[:, None] * signal * scale[None, :]
    standardized = (steps.diag() / signal.diag()).mean()
    variance, rotation = torch.linalg.eigh(signal)
    basis = rotation * variance.rsqrt()
    eigen = torch.linalg.eigvalsh(basis.T @ steps @ basis)
    assert variance.min() > 0 and torch.isfinite(eigen).all()
    return dict(
        regularized=float(objective(codes.double())),
        white=float(eigen.mean()),
        smoothest=float(eigen[:16].mean()),
        roughest=float(eigen[16:].mean()),
        native=float(standardized),
        rank=float(normalized.trace() ** 2 / normalized.square().sum()),
        rms=float(codes.square().mean().sqrt()),
    )


def check() -> None:
    generator = torch.Generator().manual_seed(411)
    z = torch.randn(4, 32, 12, 16, generator=generator, dtype=torch.float64, requires_grad=True)
    white = objective(z, 0)
    matrix = torch.randn((32, 32), generator=generator, dtype=z.dtype)
    rotation = torch.linalg.qr(matrix)[0]
    change = rotation * torch.linspace(0.1, 10, 32, dtype=z.dtype)
    torch.testing.assert_close(white, objective((z.movedim(1, -1) @ change).movedim(-1, 1), 0))
    torch.testing.assert_close(objective(z), objective(z * 11.3 + 1.5))
    torch.testing.assert_close(objective(z), objective(z.transpose(2, 3)))
    torch.testing.assert_close(objective(z * 0), z.new_tensor(2.0))
    fixed = z.detach().mean((2, 3), keepdim=True).expand_as(z)
    assert 2 * 29 / 32 <= objective(fixed) < 1.82
    full = torch.randn(256, 32, 1, 1, generator=generator, dtype=z.dtype).expand(-1, -1, 12, 16)
    assert objective(full) < 0.005 and 1.8 < white.item() < 2.2
    exact = torch.autograd.grad(objective(z), z)[0]
    size = 1e-5
    delta = torch.randn(z.shape, generator=generator, dtype=z.dtype)
    estimate = (objective(z + size * delta) - objective(z - size * delta)) / (2 * size)
    torch.testing.assert_close(estimate, (delta * exact).sum(), atol=1e-8, rtol=1e-6)
    assert objective(z - exact) < objective(z)
    print(
        "Validated spatial objective", float(white.detach()), float(estimate.detach()), flush=True
    )


def report(seed: int) -> None:
    rows = [json.loads(path.read_text()) for path in sorted(OUTPUT.glob(f"seed_{seed}/*.json"))]
    assert len({row["samples"] for row in rows}) == 1
    print(
        "mode teacher penalty seed PSNR KVAE_first KVAE_last accuracy native white smoothest roughest rank rms"
    )
    for record in rows:
        last = record["points"][-1]
        print(
            record["mode"],
            record["weight"],
            record["spatial"],
            record["seed"],
            *(
                round(last[key], 5)
                for key in (
                    "psnr",
                    "first",
                    "last",
                    "accuracy",
                    "native",
                    "white",
                    "smoothest",
                    "roughest",
                    "rank",
                    "rms",
                )
            ),
        )


def gradients() -> None:
    """Compare penalty and raw KVAE target gradients at initialization and after alignment."""
    from subspace_pilot import RUN, load_run

    cache = torch.load(INPUTS, map_location="cpu", weights_only=True, mmap=True)
    run = load_run(RUN)
    torch.manual_seed(0)
    for name in ("initial", "0123", "0127", "0130", "0131"):
        model = run.build() if name == "initial" else model_for(name, "cpu")
        model.to(memory_format=torch.channels_last).eval()
        table = []
        for i in range(8):
            batch = cache["images"][i * BATCH : (i + 1) * BATCH].contiguous(
                memory_format=torch.channels_last
            )
            z = model.posterior(batch)[0]
            target = 0.1 * (z[0] - cache["raw"][i]).square().mean()
            loss = objective(z)
            parts = []
            for term in (target, loss):
                parts.append(
                    torch.autograd.grad(term, (z, model.encoder[-1].weight), retain_graph=True)
                )
            ratios = [float(a.norm() / b.norm()) for a, b in zip(*parts, strict=True)]
            table.append([float(loss.detach()), float(target.detach()), *ratios])
        print(
            name,
            "loss teacher ratio_latent ratio_encoder",
            np.round(np.median(table, axis=0), 6).tolist(),
            flush=True,
        )
        write_json(OUTPUT / "gradients" / f"{name}.json", dict(steps=table))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--gradients", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--mode", choices=("none", "raw"))
    parser.add_argument("--strength", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    if args.check:
        check()
    if args.gradients:
        gradients()
    if args.report:
        report(args.seed)
    if args.mode is not None:
        from subspace_pilot import experiment

        assert args.strength >= 0
        experiment(args.mode, args.seed, args.strength, args.smoke)


if __name__ == "__main__":
    main()
