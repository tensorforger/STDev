"""Check which LR to HR transfers become easier with a small nonlinear correction to the same affine map."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from cross_upscale import PCA, PLOT, pca_source, read_pair, source_pixels
from linear_upscale import (
    COUNT,
    OUTPUT,
    Experiment,
    design,
    downsample,
    fit,
    indices,
    photo_mean,
    pixels,
    scales,
    tile,
    write_json,
)

NAMES = ("flux2", "0132", "0133", "0130")
LABELS = {"flux2": "FLUX.2", PCA: "RGB PCA"}
TARGETS = (*NAMES, "rgb")
SOURCES = (*NAMES, PCA)
TAG = "cross-" + "-".join(NAMES)
FOLDER = OUTPUT / "nonlinear"
SAMPLES = COUNT * 64 * 64
BATCH = 1024
STEPS = 4096
LR = 0.001
WIDTH = 512


def prior() -> dict:
    result = json.loads((OUTPUT / f"{TAG}.json").read_text())
    assert (
        result["names"] == list(NAMES)
        and result["train"] == indices(20000).tolist()
        and result["axis"] == indices(1000).tolist()
    )
    return result


def read_source(name: str, record: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Get matching train and Axis matrices [524288,288] in photo-major order."""
    if name == PCA:
        train, axis = pixels(False, 1024), pixels(True, 1024)
        low, identity = source_pixels(axis)
        assert identity == record["resize"]
        a, b, fraction = pca_source(downsample(train), low)
        assert abs(fraction - record["pca_fraction"]) < 1e-8
    else:
        experiment = Experiment(name, False)
        assert experiment.statistics()["identity"]["weights"] == record["weights"][name]
        a, b = [read_pair(experiment, v)[1] for v in (False, True)]
    return design(a), design(b)


def read_target(name: str, record: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Get train and Axis targets [524288,128] in HR standard units or [524288,768] RGB in [0,1]."""
    if name == "rgb":
        return tile(pixels(False, 1024), 16) / 255, tile(pixels(True, 1024), 16) / 255
    experiment = Experiment(name, False)
    stats = experiment.statistics()
    assert stats["identity"]["weights"] == record["weights"][name]
    high, axis = [read_pair(experiment, v)[0] for v in (False, True)]
    center = high.mean((0, 2, 3), keepdim=True)
    _, spread, _ = scales(stats, "cpu")
    y, truth = [tile((row - center) / spread, 2) for row in (high, axis)]
    np.testing.assert_allclose(photo_mean(truth.square()).numpy(), record["power"][name], rtol=1e-6)
    return y, truth


def initialize(seed: int, outputs: int) -> nn.Module:
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(288, WIDTH),
        nn.GELU(),
        nn.Linear(WIDTH, WIDTH),
        nn.GELU(),
        nn.Linear(WIDTH, outputs),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def fingerprint(net: nn.Module) -> str:
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().numpy())
    return h.hexdigest()


def batches(seed: int, steps: int) -> torch.Tensor:
    """Return [steps,1024] integer row indices, one new permutation each epoch."""
    g = torch.Generator().manual_seed(seed + 763)
    count = math.ceil(steps * BATCH / SAMPLES)
    return torch.cat([torch.randperm(SAMPLES, generator=g) for _ in range(count)])[
        : steps * BATCH
    ].view(steps, BATCH)


@torch.no_grad()
def evaluate(
    net: nn.Module, x: torch.Tensor, initial: torch.Tensor, y: torch.Tensor, scale: float, rgb: bool
) -> list[float]:
    """Per-photo MSE for standardized latent [N,128] or PSNR on clipped RGB [N,768], from [N,288] inputs."""
    rows = []
    for feature, linear, target in zip(
        x.split(8192), initial.split(8192), y.split(8192), strict=True
    ):
        prediction = linear + net(feature).double() * scale
        if rgb:
            prediction.clamp_(0, 1)
        rows.append((prediction - target).square().mean(1))
    mean = photo_mean(torch.cat(rows))
    return (-10 * mean.log10() if rgb else mean).tolist()


def train(
    x: torch.Tensor,
    query: torch.Tensor,
    residual: torch.Tensor,
    initial: torch.Tensor,
    truth: torch.Tensor,
    seed: int,
    rgb: bool,
    smoke: bool,
) -> dict:
    """Fit [N,288] standardized features to [N,128 or 768] residuals with equal initialization and draws within each task."""
    scale = float(residual.square().mean().sqrt())
    residual = (residual / scale).float()
    steps = 16 if smoke else STEPS
    net = initialize(seed, truth.shape[1])
    order = batches(seed, steps)
    result = dict(
        initial=fingerprint(net),
        order=hashlib.sha256(order.numpy()).hexdigest(),
        batch=BATCH,
        steps=steps,
        scale=scale,
        lr=LR,
        parameters=sum(p.numel() for p in net.parameters()),
        seed=seed,
        points={},
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.01)
    total = 0.0
    started = time.monotonic()
    for i, ids in enumerate(order):
        if i == 0:
            with torch.no_grad():
                assert net(x[:BATCH]).abs().max() == 0
        warmup = min(1.0, (i + 1) / 100)
        decay = min(1.0, 2 * (1 - i / steps))
        optimizer.param_groups[0]["lr"] = LR * warmup * decay
        optimizer.zero_grad(set_to_none=True)
        loss = (net(x[ids]) - residual[ids]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item()
        if i + 1 in (512, 2048, steps):
            result["points"][str(i + 1)] = dict(
                values=evaluate(net, query, initial, truth, scale, rgb), mean_train=total / (i + 1)
            )
    result["seconds"] = time.monotonic() - started
    return result


def run(name: str, seed: int, smoke: bool) -> None:
    record = prior()
    x, query = read_source(name, record)
    std, mean = torch.std_mean(x, dim=0, correction=0)
    assert x.shape == query.shape == (SAMPLES, 288) and torch.all(std > 0)
    a = ((x - mean) / std).float()
    b = ((query - mean) / std).float()
    for target in ["flux2", "rgb"] if smoke else TARGETS:
        rgb = target == "rgb"
        y, truth = read_target(target, record)
        weight, bias = fit(x, y)
        residual = y - (x @ weight + bias)
        initial = query @ weight + bias
        del y
        expected = np.asarray(record["rgb_psnr"][name] if rgb else record["error"][name][target])
        check = photo_mean(((initial.clamp(0, 1) if rgb else initial) - truth).square())
        np.testing.assert_allclose(
            (-10 * check.log10() if rgb else check).numpy(), expected, atol=1e-5, rtol=1e-6
        )
        result = train(a, b, residual, initial, truth, seed, rgb, smoke)
        del initial, truth, residual
        result.update(
            name=name,
            target=target,
            weights=record["weights"],
            rgb=record["rgb"],
            control=expected.tolist(),
        )
        last = result["points"][str(result["steps"])]["values"]
        assert np.isfinite(last).all() and len(last) == COUNT
        print(
            name,
            target,
            round(result["seconds"], 2),
            round(expected.mean(), 5),
            round(float(np.mean(last)), 5),
            flush=True,
        )
        if not smoke:
            write_json(FOLDER / f"{name.replace(' ', '-')}-{target}-{seed}.json", result)


def report(seed: int) -> dict:
    record = prior()
    rng = np.random.default_rng(20261212)
    indices = rng.integers(0, COUNT, (10000, COUNT))

    def draws(values: list[float]) -> np.ndarray:
        data = np.asarray(values)
        return np.r_[data.mean(), data[indices].mean(1)]

    def interval(x: np.ndarray, y: np.ndarray) -> list[float]:
        delta = x - y
        return [float(delta[0]), *np.quantile(delta[1:], [0.025, 0.975]).tolist()]

    summary = {}
    orders = set()
    for target in TARGETS:
        values = {}
        initializations = set()
        scale = None if target == "rgb" else draws(record["power"][target])
        for source in SOURCES:
            row = json.loads(
                (FOLDER / f"{source.replace(' ', '-')}-{target}-{seed}.json").read_text()
            )
            assert row["name"] == source and row["target"] == target and row["seed"] == seed
            assert row["weights"] == record["weights"] and row["rgb"] == record["rgb"]
            assert row["steps"] == STEPS and row["batch"] == BATCH and row["lr"] == LR
            initializations.add(row["initial"])
            orders.add(row["order"])
            results = [
                row["control"],
                *(row["points"][str(step)]["values"] for step in (512, 2048, STEPS)),
            ]
            values[source] = np.stack(
                [draws(v) if scale is None else 100 * (1 - draws(v) / scale) for v in results]
            )
        assert len(initializations) == 1 and len(orders) == 1
        reference = values[PCA if target == "rgb" else target][-1]
        summary[target] = {}
        for source, traces in values.items():
            summary[target][source] = dict(
                scores=traces[:, 0].tolist(),
                improvement=interval(traces[-1], traces[0]),
                difference=interval(traces[-1], reference),
                vs_pca=interval(traces[-1], values[PCA][-1]),
            )
            print(target, source, *np.round(traces[:, 0], 3))
    write_json(FOLDER / f"comparison-{seed}.json", summary)
    return summary


def plot(summary: dict, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5.75), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(left=0.095, right=0.965, top=0.75, bottom=0.21, wspace=0.31)
    fig.text(
        0.028,
        0.924,
        "What does a nonlinear readout recover?",
        fontsize=17,
        weight="bold",
        color="#112839",
    )
    fig.text(
        0.028,
        0.866,
        "512 → 1024    /    128 Axis photos    /    Learned correction to a fixed linear fit    /    4,096 updates on 128 training photos",
        fontsize=10,
        color="#495e6c",
    )
    vals = np.asarray([[summary[t][s]["scores"][-1] for t in NAMES] for s in SOURCES])
    left.imshow(vals, cmap="Blues", aspect="auto", vmin=5, vmax=max(80, vals.max() + 5))
    left.set_title(
        "HR latent variance explained (%)", loc="left", weight="bold", pad=12, fontsize=11
    )
    left.set_xticks(range(len(NAMES)), [LABELS.get(n, n) for n in NAMES])
    left.set_yticks(range(len(SOURCES)), [LABELS.get(n, n) for n in SOURCES])
    left.set_xlabel("HR target held fixed in each column", labelpad=9)
    left.set_ylabel("LR source", labelpad=8)
    for i, s in enumerate(SOURCES):
        for j, t in enumerate(NAMES):
            left.text(
                j,
                i,
                f"{vals[i, j]:.1f}",
                color="white" if vals[i, j] > 51 else "#172c36",
                ha="center",
                va="center",
                weight="bold" if s == t else "normal",
            )
    for s, color in zip(
        SOURCES, ("#284e87", "#bd512b", "#278a85", "#8e439f", "#ba841f"), strict=True
    ):
        right.plot(
            range(4),
            summary["rgb"][s]["scores"],
            label=LABELS.get(s, s),
            color=color,
            marker="o",
            linewidth=2.1,
        )
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8, frameon=False)
    right.set_xticks(range(4), ["Linear", "512", "2,048", "4,096"])
    right.set_title(
        "Direct HR pixel prediction (dB)", loc="left", weight="bold", pad=12, fontsize=11
    )
    right.grid(axis="y", c="#d7e2e9")
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.text(
        0.028,
        0.039,
        "Bold cells use one VAE at both resolutions. RGB PCA retains 32 directions per 8 × 8 tile. No diffusion sampler or decoder.",
        fontsize=9,
        color="#495e6c",
    )
    PLOT.mkdir(exist_ok=True, parents=True)
    fig.savefig(PLOT / f"nonlinear-{seed}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", choices=(*NAMES, "pca"))
    parser.add_argument("--seed", type=int, default=8803)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    if args.report_only:
        plot(report(args.seed), args.seed)
        return
    assert args.sources
    for name in args.sources:
        run(PCA if name == "pca" else name, args.seed, args.smoke)


if __name__ == "__main__":
    main()
