"""Cross LR encoders and fixed HR targets to separate linear accessibility from target difficulty."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional

from stdev.paths import DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from linear_upscale import (
    COUNT,
    OUTPUT,
    RIDGE,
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
from protocol import SUITE

PLOT = DEV_DIRECTORY / "ar09_vae" / "images" / "steppe"
PCA = "RGB PCA"
LABELS = {"flux2": "FLUX.2", "0132": "0132", "0133": "0133", "0130": "0130", PCA: "RGB PCA"}


def source_pixels(high: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Get actual Axis LR bytes [128,3,512,512] and check the training resize on HR bytes [128,3,1024,1024]."""
    directory = SUITE.dataset_directory / "low_resolution"
    array = np.stack(
        [
            cv2.cvtColor(cv2.imread(str(directory / f"{index:04d}.png")), cv2.COLOR_BGR2RGB)
            for index in indices(1000)
        ]
    )
    low = torch.from_numpy(array).permute(0, 3, 1, 2)
    delta = low.short() - downsample(high).short()
    return low, dict(
        sha256=hashlib.sha256(array).hexdigest(),
        different_bytes=int(torch.count_nonzero(delta)),
        max_delta=delta.abs().max().item(),
    )


def pca_source(train: torch.Tensor, axis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fit 32 principal components on training-only 8×8 RGB patches, return two [128,32,64,64] codes and variance fraction."""
    a, b = tile(train, 8), tile(axis, 8)
    mean = a.mean(0)
    a -= mean
    variance, matrix = torch.linalg.eigh(a.T @ a)
    keep = matrix[:, -32:]
    torch.testing.assert_close(keep.T @ keep, torch.eye(32, dtype=torch.double))
    return (
        (a @ keep).reshape(COUNT, 64, 64, 32).movedim(-1, 1),
        ((b - mean) @ keep).reshape(COUNT, 64, 64, 32).movedim(-1, 1),
        (variance[-32:].sum() / variance.sum()).item(),
    )


def interpolation(source: torch.Tensor, target: torch.Tensor, mode: str) -> list[float]:
    """Per-photo PSNR of floating point 2× interpolation of [128,3,512,512] bytes against HR [128,3,1024,1024]."""
    estimate = functional.interpolate(
        source.float(), scale_factor=2, mode=mode, align_corners=False
    ).clamp_(0, 255)
    return (-10 * photo_mean(((estimate - target) / 255).square().double()).log10()).tolist()


def read_pair(experiment: Experiment, evaluation: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Read HR [128,32,128,128] and LR [128,32,64,64] posterior means in cache order."""
    high, low = experiment.maps(evaluation=evaluation)
    rows = indices(len(high))
    return torch.from_numpy(high[rows]).float(), torch.from_numpy(low[rows]).float()


def predict(
    x: torch.Tensor, y: torch.Tensor, query: torch.Tensor, truth: torch.Tensor
) -> list[float]:
    """Fit training matrices [M,288] → [M,128], return validation MSE per photo on the same matrix shapes."""
    weight, bias = fit(x, y)
    return photo_mean((query @ weight + bias - truth).square()).tolist()


@torch.inference_mode()
def measure(names: list[str], path: Path) -> dict:
    cv2.setNumThreads(1)
    train, axis = pixels(False, 1024), pixels(True, 1024)
    rgb = [
        hashlib.sha256(x.permute(0, 2, 3, 1).contiguous().numpy()).hexdigest()
        for x in [train, axis]
    ]
    low, resize = source_pixels(axis)
    result = dict(
        names=names,
        train=indices(20000).tolist(),
        axis=indices(1000).tolist(),
        rgb=rgb,
        resize=resize,
        ridge=RIDGE,
        baseline={mode: interpolation(low, axis, mode) for mode in ["bilinear", "bicubic"]},
        weights={},
        power={},
        error={},
        rgb_psnr={},
    )
    sources, targets, controls = {}, {}, {}
    for name in names:
        experiment = Experiment(name, False)
        stats = experiment.statistics()
        control = json.loads((OUTPUT / "1024" / f"{name}.json").read_text())
        for key in ["rgb", "train", "axis", "ridge"]:
            assert result[key] == control[key]
        assert control["weights"] == stats["identity"]["weights"]
        result["weights"][name] = control["weights"]
        high, source = read_pair(experiment, False)
        target, query = read_pair(experiment, True)
        _, spread, _ = scales(stats, "cpu")
        center = high.mean((0, 2, 3), keepdim=True)
        y, truth = [tile((row - center) / spread, 2) for row in (high, target)]
        targets[name] = y, truth
        sources[name] = source, query
        result["power"][name] = photo_mean(truth.square()).tolist()
        controls[name] = control["metrics"]
        np.testing.assert_allclose(controls[name]["target"], result["power"][name], rtol=1e-6)
    p, q, fraction = pca_source(downsample(train), low)
    sources[PCA] = (p, q)
    result["pca_fraction"] = fraction
    for name, pair in sources.items():
        x, query = map(design, pair)
        result["error"][name] = {
            target: predict(x, y, query, truth) for target, (y, truth) in targets.items()
        }
        if name != PCA:
            result["rgb_psnr"][name] = controls[name]["rgb_psnr"]
            np.testing.assert_allclose(
                result["error"][name][name], controls[name]["local_hr"], rtol=0.0001
            )
        else:
            weight, bias = fit(x, tile(train, 16) / 255)
            prediction = (query @ weight + bias).clamp_(0, 1)
            result["rgb_psnr"][name] = (
                -10 * photo_mean((prediction - tile(axis, 16) / 255).square()).log10()
            ).tolist()
        print(name, "done", flush=True)
    write_json(path, result)
    return result


def compare(result: dict) -> dict:
    rng = np.random.default_rng(20261212)
    indices = rng.integers(0, COUNT, (10000, COUNT))

    def estimates(array: list[float]) -> np.ndarray:
        values = np.asarray(array)
        assert values.shape == (COUNT,) and np.all(np.isfinite(values))
        return np.r_[values.mean(), values[indices].mean(axis=1)]

    def difference(values: np.ndarray, baseline: np.ndarray) -> list[float]:
        delta = values - baseline
        return [float(values[0]), float(delta[0]), *np.quantile(delta[1:], [0.025, 0.975]).tolist()]

    names = result["names"]
    summary = dict(
        interpolation={k: float(np.mean(v)) for k, v in result["baseline"].items()},
        resize=result["resize"],
        fraction=result["pca_fraction"],
        targets={},
        rgb={},
    )
    for target in names:
        power = estimates(result["power"][target])
        scores = {
            name: 100 * (1 - estimates(error[target]) / power)
            for name, error in result["error"].items()
        }
        summary["targets"][target] = {
            name: difference(values, scores[target]) for name, values in scores.items()
        }
    psnr = {name: estimates(values) for name, values in result["rgb_psnr"].items()}
    summary["rgb"] = {name: difference(values, psnr["flux2"]) for name, values in psnr.items()}
    return summary


def plot(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sources = list(summary["rgb"])
    targets = list(summary["targets"])
    labels = [LABELS.get(n, n) for n in sources]
    values = np.array([[summary["targets"][t][s][0] for t in targets] for s in sources])
    fig, (grid, bars) = plt.subplots(
        1, 2, figsize=(11.8, 5.25), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(left=0.095, right=0.965, top=0.75, bottom=0.18, wspace=0.31)
    fig.text(
        0.028,
        0.924,
        "How much can a linear model read from each low-resolution code?",
        fontsize=16,
        weight="bold",
        color="#112839",
    )
    fig.text(
        0.028,
        0.864,
        "Fit on 128 training photos    /    Test on 128 Axis photos    /    512 → 1024    /    3 × 3 latent neighborhood",
        fontsize=10,
        color="#495e6c",
    )
    grid.imshow(
        values,
        cmap="Blues",
        aspect="auto",
        vmin=min(10, values.min() - 4),
        vmax=max(70, values.max() + 5),
    )
    grid.set_title(
        "HR latent variance explained (%)", loc="left", weight="bold", pad=12, fontsize=11
    )
    grid.set_xticks(range(len(targets)), [LABELS.get(t, t) for t in targets])
    grid.set_yticks(range(len(sources)), labels)
    grid.set_xlabel("HR target held fixed in each column", labelpad=9)
    grid.set_ylabel("LR source", labelpad=8)
    for i, source in enumerate(sources):
        for j, target in enumerate(targets):
            grid.text(
                j,
                i,
                f"{values[i, j]:.1f}",
                va="center",
                ha="center",
                color="white" if values[i, j] > 44 else "#172c36",
                weight="bold" if source == target else "normal",
            )
    scores = [summary["rgb"][name][0] for name in sources]
    bars.barh(
        range(len(sources)),
        scores,
        color=["#518ca0", "#518ca0", "#518ca0", "#13776a", "#bd7726"][: len(sources)],
        height=0.58,
    )
    bars.set_yticks(range(len(sources)), labels)
    bars.set_ylim(len(sources) - 0.5, -0.5)
    bars.set_xlim(0, max(max(scores), summary["interpolation"]["bicubic"]) + 5)
    bars.set_title(
        "Direct HR pixel prediction (dB)", loc="left", weight="bold", pad=12, fontsize=11
    )
    bars.set_xlabel("Mean PSNR across photos", labelpad=9)
    for i, value in enumerate(scores):
        bars.text(value + 0.3, i, f"{value:.2f}", va="center", fontsize=10)
    for ax in (grid, bars):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    bars.grid(visible=True, axis="x", c="#d7e2e9", alpha=0.7)
    bars.set_axisbelow(True)
    fig.text(
        0.028,
        0.032,
        "Bold cells use one VAE at both resolutions. RGB PCA retains 32 directions per 8 × 8 tile. No diffusion sampler or decoder.",
        fontsize=9,
        color="#495e6c",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    assert "flux2" in args.models and len(args.models) == len(set(args.models))
    tag = "cross-" + "-".join(args.models)
    path = OUTPUT / f"{tag}.json"
    record = json.loads(path.read_text()) if args.report_only else measure(args.models, path)
    assert record["names"] == args.models
    summary = compare(record)
    print(json.dumps(summary, indent=2))
    write_json(OUTPUT / f"{tag}-summary.json", summary)
    plot(summary, PLOT / f"{tag}.png")


if __name__ == "__main__":
    main()
