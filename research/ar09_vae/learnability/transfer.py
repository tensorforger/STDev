"""Measure how much of a reference code is recoverable by a pointwise linear map."""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from common import NUM_TRAIN, RESULTS, cache_file, unpack, write_json
from latent_probe import pooled, ridge


def views(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The center-crop train and validation codes [N,32,16,16] as standardized fp32 tensors."""
    data = torch.load(cache_file(name), weights_only=True, map_location="cpu", mmap=True)
    train = unpack(data["train"][:NUM_TRAIN].float())
    val = ((data["validation"] - data["center"]) / data["deviation"]).bfloat16().float()
    return train.contiguous(), val.contiguous()


def linear_map(train: torch.Tensor, target: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """Fit [N,32,h,w] paired train grids and predict reference values on [M,32,h,w] grids."""
    x = train.movedim(1, -1).reshape(-1, 32)
    y = target.movedim(1, -1).reshape(-1, 32)
    xbar = x.mean(0)
    ybar = y.mean(0)
    x = x - xbar
    y = y - ybar
    fit = torch.linalg.solve(
        (x.T @ x).double() / len(x) + torch.eye(32, dtype=torch.float64) * 1e-5,
        (x.T @ y).double() / len(x),
    )
    return functional.conv2d(val, fit.T.float()[:, :, None, None], ybar - xbar @ fit.float())


def energy(z: torch.Tensor) -> torch.Tensor:
    """Partition mean-square feature energy of [N,32,16,16] grids into five spatial bands."""
    values = []
    for _ in range(4):
        down = functional.avg_pool2d(z, 2)
        values.append(z.square().mean() - down.square().mean())
        z = down
    values.append(z.square().mean())
    result = torch.stack(values)
    assert (result >= -1e-7).all()
    return result


@torch.inference_mode()
def measure(name: str, train_reference: torch.Tensor, val_reference: torch.Tensor) -> dict:
    """Analyze standardized [N,32,16,16] codes against paired training and validation references."""
    a, b = views(name)
    aligned = linear_map(a, train_reference, b)
    total = energy(b)
    expected = energy(val_reference)
    difference = energy(aligned - val_reference)
    r2 = 1 - difference / expected
    accuracy = ridge(pooled(train_reference), pooled(aligned))
    fresh = ridge(pooled(a), pooled(b))
    result = dict(
        direct_cosine=float(
            functional.cosine_similarity(b.flatten(), val_reference.flatten(), dim=0)
        ),
        band_energy=(total / total.sum()).tolist(),
        recovered_r2=r2.tolist(),
        total_r2=float(1 - difference.sum() / expected.sum()),
        transferred_accuracy=accuracy,
        native_accuracy=fresh,
    )

    def row(values: list[float]) -> str:
        return "  ".join(f"{value:.3f}" for value in values)

    print(
        name,
        row(result["band_energy"]),
        " / ",
        row(r2.tolist()),
        " / ",
        row([result["total_r2"], accuracy, fresh]),
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--target", default="flux2")
    args = parser.parse_args()
    assert all(name.isalnum() for name in [args.target, *args.models])
    train, val = views(args.target)
    print(
        "VAE, fraction in 1/2/4/8/mean, recovered R² in each band, total R², transferred class, native class"
    )
    for name in args.models:
        result = measure(name, train, val)
        if name == args.target:
            assert min(result["recovered_r2"]) > 0.99999
            assert result["transferred_accuracy"] == result["native_accuracy"]
        write_json(RESULTS / name / f"linear_to_{args.target}.json", result)


if __name__ == "__main__":
    main()
