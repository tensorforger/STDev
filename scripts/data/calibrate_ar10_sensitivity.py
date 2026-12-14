"""Calibrate low-rank latent projections using local opacity gradients of the frozen decoder."""

import argparse
import json
import sys
from pathlib import Path

import torch

from stdev.paths import RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from calibrate_ar10_gray import DESTINATION as GRAY
from calibrate_ar10_gray import signature, sources, spectrum
from interface import LocalKVAE

DESTINATION = TRAINING_DATA_DIRECTORY / "ar10_gray_sensitivity_0133"
RANKS = (1, 2, 4, 6, 8, 12, 16, 24, 32)
SEED = 1829


def solve(moment: torch.Tensor, metric: torch.Tensor, logvar: torch.Tensor) -> dict:
    """Fit nested orthonormal rows from [32,32] moments and [N,32] raw log variances."""
    energy = (moment * metric).sum()
    assert energy > 0 and metric.isfinite().all()
    values, vectors = torch.linalg.eigh(moment)
    assert values.min() > 0
    root = (vectors * values.sqrt()) @ vectors.T
    inverse = (vectors * values.rsqrt()) @ vectors.T
    eigen, basis = torch.linalg.eigh(root @ metric @ root)
    target = inverse @ basis.flip(1)
    orthogonal, _ = torch.linalg.qr(target)
    rotation = orthogonal.T
    rotation = rotation * rotation.gather(1, rotation.abs().argmax(1, keepdim=True)).sign()
    torch.testing.assert_close(rotation @ rotation.T, torch.eye(32, dtype=torch.float64))
    square = rotation.square()
    offset = ((logvar.exp() @ square.T).log() - logvar @ square.T).mean(0)
    record = dict(basis=rotation.float().contiguous(), bias_correction=offset.float(), ranks={})
    baseline = spectrum(moment)["basis"].double()
    for rank in RANKS:
        keep = rotation[:rank]
        small = keep @ moment @ keep.T
        lift = torch.linalg.solve(small, keep @ moment).T.contiguous()
        torch.testing.assert_close(keep @ lift, torch.eye(rank, dtype=torch.float64))
        residual = moment - lift @ small @ lift.T
        loss = (residual * metric).sum() / energy
        optimum = 1 - eigen.flip(0)[:rank].sum() / energy
        torch.testing.assert_close(loss, optimum, atol=1e-8, rtol=1e-8)
        ordinary = baseline[:rank]
        error = torch.eye(32, dtype=torch.float64) - ordinary.T @ ordinary
        original = (metric * (error @ moment @ error.T)).sum() / energy
        assert loss <= original + 1e-6
        record["ranks"][str(rank)] = dict(
            lift=lift.float(),
            relative_loss=float(loss),
            pca_loss=float(original),
            latent_loss=float(residual.trace() / moment.trace()),
            gain=float(torch.linalg.svdvals(lift)[0]),
        )
    return record


def measure(smoke: bool) -> None:
    torch.set_num_threads(13)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    alpha, manifest = sources()
    checkpoint = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    prior = json.loads((GRAY / "manifest.json").read_text())
    assert prior["weights"] == signature(checkpoint)
    assert all(prior[k] == value for k, value in manifest.items())
    file = DESTINATION / "basis.pt"
    if smoke:
        alpha = alpha[:4]
    else:
        assert not file.exists()
    model = LocalKVAE().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    points = []
    metrics = {key: torch.zeros(32, 32, dtype=torch.float64) for key in ("uniform", "edges")}
    for planes in alpha.split(4):
        opacity = planes.float() / 127.5 - 1
        pixels = opacity.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        means, logvar = model.posterior(pixels)
        points.append(torch.cat((means, logvar), 1).permute(0, 2, 3, 1).reshape(-1, 64))
        z = means.detach().requires_grad_()
        decoded = model.reconstruct(z).mean(1, keepdim=True)
        neighborhood = torch.nn.functional.max_pool2d
        sharp = (neighborhood(opacity, 3, 1, 1) + neighborhood(-opacity, 3, 1, 1)) > 16 / 255
        signs = torch.randint(2, decoded.shape, generator=gen).float().mul_(2).sub_(1)
        for key in metrics:
            noise = signs if key == "uniform" else signs * (1 + 2 * sharp.float())
            grad = torch.autograd.grad(decoded, z, noise, retain_graph=key == "uniform")[0]
            grads = grad.permute(0, 2, 3, 1).reshape(-1, 32).double()
            metrics[key].addmm_(grads.T, grads)
    mean, variance = torch.cat(points).double().chunk(2, dim=1)
    moment = mean.T @ mean / len(mean)
    moment.diagonal().add_(moment.diagonal().mean() * 1e-7)
    report = dict(weights=prior["weights"], source=prior["alpha"], metric={}, moment=moment)
    for name, value in metrics.items():
        metric = value / len(mean)
        group = solve(moment, metric, variance)
        group["metric"] = metric
        report["metric"][name] = group
        for rank, entry in group["ranks"].items():
            print(
                name,
                rank,
                *(round(entry[k], 6) for k in ("pca_loss", "relative_loss", "latent_loss", "gain")),
                flush=True,
            )
    if not smoke:
        DESTINATION.mkdir(exist_ok=True, parents=True)
        torch.save(report, file.with_suffix(".tmp"))
        file.with_suffix(".tmp").replace(file)
        metadata = dict(
            weights=prior["weights"],
            source=prior["alpha"],
            sha256=signature(file),
            count=len(alpha),
            seed=SEED,
            precision="fp32",
            device="cpu",
        )
        (DESTINATION / "manifest.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    measure(args.smoke)


if __name__ == "__main__":
    main()
