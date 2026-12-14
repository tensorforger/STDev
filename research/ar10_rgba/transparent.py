"""Evaluate the two fixed views of each foreground in the AR10 held-out pool."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import BENCHMARK_CACHE_DIRECTORY, REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).parent))
from interface import NAME, TEST

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/ar09_vae"))
from patch_effect import distance, moments, network

CACHE = BENCHMARK_CACHE_DIRECTORY / NAME
FEATURES = CACHE / "renders.pt"
AXIS = BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy"
BACKGROUNDS = ("black", "white", "color", "photo")
TRUSTED = ("text", "art", "cutout", "soft")
COUNT = 1024
BATCH = 16
DIGEST = "5490d0d846d96e3d3fc8120b7433021d6c960b7105f4fbc7f0af57cc082f09e6"


def data() -> tuple[np.ndarray, list[dict]]:
    """Return two [256,256,4] uint8 RGBA views per asset, including metadata."""
    manifest = json.loads((TEST / "manifest.json").read_text())
    assert manifest["sha256"] == DIGEST
    rows = manifest["assets"]
    assert len(rows) == 1686
    assert all(r["kind"] in TRUSTED and r["trusted"] for r in rows[:COUNT])
    assert not any(r["kind"] in TRUSTED for r in rows[COUNT:])
    pixels = np.load(TEST / "rgba.npy", mmap_mode="r")
    return pixels.reshape(-1, 256, 256, 4), rows


def background(index: np.ndarray, axis: np.ndarray) -> torch.Tensor:
    """Fixed [B,4,3,256,256] backgrounds in the stored nonlinear RGB space, range [0,1]."""
    ids = (index * 739 + 119) % 1000
    photos = np.stack(
        [
            axis[
                j,
                128 + (i % 3) * 256 : 384 + (i % 3) * 256,
                128 + ((i // 3) % 3) * 256 : 384 + ((i // 3) % 3) * 256,
            ]
            for i, j in zip(index, ids, strict=True)
        ]
    )
    photo = torch.from_numpy(photos).cuda().permute(0, 3, 1, 2).float() / 255.0
    hue = photo.new_tensor([[32, 191, 244], [235, 57, 139], [53, 204, 82], [252, 181, 31]])[
        torch.as_tensor(index % 4, device="cuda")
    ]
    return torch.stack(
        [
            torch.zeros_like(photo),
            torch.ones_like(photo),
            (hue[:, :, None, None] / 255).expand_as(photo),
            photo,
        ],
        1,
    )


def blend(rgba: torch.Tensor, canvas: torch.Tensor) -> torch.Tensor:
    """Straight [B,4,H,W] and [B,K,3,H,W] in [0,1] to byte-rounded [B,K,3,H,W] in [0,1]."""
    alpha = rgba[:, None, 3:]
    rgb = rgba[:, None, :3]
    return (rgb * alpha + canvas * (1 - alpha)).clamp(0, 1).mul(255).round().div(255)


def to_device(pixels: np.ndarray) -> torch.Tensor:
    """Copy [N,H,W,4] byte RGBA to CUDA FP32 [N,4,H,W] in [0,1]."""
    return torch.from_numpy(np.array(pixels, copy=True)).cuda().permute(0, 3, 1, 2).float() / 255.0


def inception(model: nn.Module, render: torch.Tensor) -> torch.Tensor:
    """[B,4,3,256,256] float renders in [0,1] to [B,4,2048] Inception features."""
    image = render.flatten(0, 1).mul(255).round().to(torch.uint8).contiguous()
    return model(image).reshape(len(render), len(BACKGROUNDS), 2048)


@torch.no_grad()
def prepare() -> None:
    if FEATURES.exists():
        return
    CACHE.mkdir(exist_ok=True, parents=True)
    pixels, rows = data()
    axis = np.load(AXIS, mmap_mode="r")
    model = network("cuda")
    parts = []
    for start in range(0, 2 * COUNT, BATCH):
        indices = np.arange(start, start + BATCH)
        rgba = to_device(pixels[indices])
        parts.append(inception(model, blend(rgba, background(indices, axis))).cpu())
    features = torch.cat(parts)
    assert features.shape == (2 * COUNT, len(BACKGROUNDS), 2048) and features.isfinite().all()
    temporary = FEATURES.with_suffix(".tmp")
    torch.save(dict(features=features, sha256=DIGEST), temporary)
    temporary.replace(FEATURES)
    print("prepared transparent reference", features.shape, flush=True)


def fid(real: torch.Tensor, predicted: torch.Tensor) -> float:
    """Exact sample FID for equal-size [N,K,2048] feature sets, including small strata."""
    if len(real) * real.shape[1] > 2048:
        return max(0.0, distance(moments(real.cpu()), moments(predicted.cpu())))
    x, y = real.flatten(0, 1).double().cpu(), predicted.flatten(0, 1).double().cpu()
    a, b = x.mean(0), y.mean(0)
    x, y = x - a, y - b
    trace = torch.linalg.svdvals(x @ y.T).sum()
    return max(
        0.0,
        float(
            (a - b).square().sum()
            + (x.square().sum() + y.square().sum() - 2 * trace) / (len(x) - 1)
        ),
    )


def zones(alpha: torch.Tensor) -> dict[str, torch.Tensor]:
    """[B,1,H,W] opacity in [0,1] to spatial masks of the same shape."""
    minimum = -functional.max_pool2d(-alpha, 3, 1, 1)
    maximum = functional.max_pool2d(alpha, 3, 1, 1)
    transition = maximum - minimum > 8 / 255
    interior = -functional.max_pool2d(-functional.pad(alpha, (4, 4, 4, 4)), 9, 1) > 0
    return dict(
        edge=transition,
        partial=(alpha > 0) & (alpha < 1),
        interior=interior & (alpha >= 26 / 255) & (alpha <= 229 / 255),
        empty=alpha == 0,
        opaque=alpha == 1,
    )


def average(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over each [B,1,H,W] region, NaN where the source lacks that region."""
    return (values * mask).flatten(1).sum(1) / mask.flatten(1).sum(1)


def alpha_metrics(source: torch.Tensor, result: torch.Tensor) -> dict[str, torch.Tensor]:
    """Two byte-quantized RGBA [B,4,H,W] in [0,1] to per-view alpha errors in [0,1] units."""
    alpha, guess = source[:, 3:], result[:, 3:]
    delta = guess - alpha
    error = delta.abs()
    masks = zones(alpha)
    grad_x = functional.pad(delta.diff(dim=3).abs(), (0, 1))
    grad_y = functional.pad(delta.diff(dim=2).abs(), (0, 0, 0, 1))
    return dict(
        alpha_mae=error.mean((1, 2, 3)),
        alpha_rms=error.square().mean((1, 2, 3)).sqrt(),
        alpha_grad=((grad_x + grad_y) / 2).mean((1, 2, 3)),
        edge_grad=average((grad_x + grad_y) / 2, masks["edge"]),
        coverage_bias=delta.mean((1, 2, 3)),
        **{key + "_mae": average(error, mask) for key, mask in masks.items()},
    )


def color_metrics(
    source: torch.Tensor,
    result: torch.Tensor,
    canvas: torch.Tensor,
    perceptual: nn.Module,
    extractor: nn.Module,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """[B,4,H,W] straight RGBA and [B,K,3,H,W] backgrounds in [0,1] to metrics and [B,K,2048] features."""
    original = blend(source, canvas)
    restored = blend(result, canvas)
    mse = (original - restored).square().mean((2, 3, 4))
    psnr = -10 * mse.clamp_min(1e-12).log10()
    original_flat = original.flatten(0, 1)
    restored_flat = restored.flatten(0, 1)
    lpips = torch.cat(
        [
            perceptual(x, y, normalize=True).flatten()
            for x, y in zip(original_flat.split(16), restored_flat.split(16), strict=True)
        ]
    ).reshape_as(mse)
    delta = source[:, :3] * source[:, 3:] - result[:, :3] * result[:, 3:]
    edge = zones(source[:, 3:])["edge"]
    fringe = average((original - restored).abs().mean((1, 2)).unsqueeze(1), edge)
    scores = dict(
        composite_psnr=psnr.mean(1),
        composite_lpips=lpips.mean(1),
        fringe_mae=fringe,
        premul_mae=delta.abs().mean((1, 2, 3)),
    )
    for i, name in enumerate(BACKGROUNDS):
        scores[name + "_psnr"] = psnr[:, i]
        scores[name + "_lpips"] = lpips[:, i]
    return scores, inception(extractor, restored)


def reduce_metrics(values: dict[str, torch.Tensor], ids: np.ndarray) -> dict[str, float]:
    """Mean by foreground over two views, omitting only empty strata from region averages."""
    summary = {}
    for key, results in values.items():
        subset = results.reshape(-1, 2)[ids].double()
        if subset.isfinite().any():
            summary[key] = float(subset.nanmean(1).nanmean())
    return summary


@torch.no_grad()
def evaluate(
    model: nn.Module,
    directory: Path,
    smoke: bool = False,
    oracle: bool = False,
    paired: bool = False,
) -> dict:
    """Compare raw posterior means in straight RGBA, then render with the exact same backgrounds."""
    directory.mkdir(exist_ok=True, parents=True)
    pixels, rows = data()
    axis = np.load(AXIS, mmap_mode="r")
    labels = np.array([row["kind"] for row in rows])
    if smoke:
        subset = np.concatenate(
            [
                np.flatnonzero(labels == name)[:2]
                for name in (*TRUSTED, "fur", "aim_transparent", "bubbles")
            ]
        )
    elif paired:
        subset = np.concatenate(
            [
                np.flatnonzero(labels == name)[:64]
                for name in (*TRUSTED, "fur", "aim_transparent", "aim_portrait")
            ]
        )
    else:
        subset = np.arange(len(rows))
    indices = (2 * subset[:, None] + np.arange(2)).reshape(-1)
    labels = labels[subset]
    clean = np.flatnonzero(subset < COUNT)
    assert np.array_equal(clean, np.arange(len(clean)))
    perceptual = _LPIPS(net="alex").eval().cuda()
    extractor = network("cuda")
    alpha_parts = []
    color_parts = []
    activations = []
    previews = []
    for start in range(0, len(indices), BATCH):
        ids = indices[start : start + BATCH]
        source = to_device(pixels[ids])
        output = model.decode(model.encode(source)).float()
        assert output.shape == source.shape and output.isfinite().all()
        result = output.clamp(0, 1).mul(255).round().div(255)
        if oracle:
            result[:, 3:] = source[:, 3:]
        alpha_parts.append(alpha_metrics(source, result))
        if ids[0] < 2 * COUNT:
            assert ids[-1] < 2 * COUNT
            values, features = color_metrics(
                source, result, background(ids, axis), perceptual, extractor
            )
            color_parts.append(values)
            activations.append(features.cpu())
        previews.append(result.mul(255).round().byte().permute(0, 2, 3, 1).cpu())

    alpha = {key: torch.cat([part[key] for part in alpha_parts]).cpu() for key in alpha_parts[0]}
    color = {key: torch.cat([part[key] for part in color_parts]).cpu() for key in color_parts[0]}
    groups = {key: np.flatnonzero(labels == key) for key in sorted(set(labels))}
    groups["native"] = clean
    groups["all"] = np.arange(len(labels))
    groups["aim"] = np.flatnonzero(np.char.startswith(labels, "aim_"))
    scores = {name: reduce_metrics(alpha, ids) for name, ids in groups.items()}
    for name in ("native", *TRUSTED):
        scores[name].update(reduce_metrics(color, groups[name]))
    generated = torch.cat(activations)
    assert generated.isfinite().all()
    if not smoke and not paired:
        record = torch.load(FEATURES, weights_only=True, map_location="cpu")
        assert record["sha256"] == DIGEST
        reference = record["features"].cuda()
        predicted = generated.cuda()
        for name in ("native", *TRUSTED):
            ids = (groups[name][:, None] * 2 + np.arange(2)).reshape(-1)
            scores[name]["composite_patch_fid"] = fid(reference[ids], predicted[ids])
        for i, name in enumerate(BACKGROUNDS):
            scores["native"][name + "_patch_fid"] = fid(
                reference[:, i : i + 1], predicted[:, i : i + 1]
            )
        np.save(directory / "render_features.npy", generated.numpy())
        np.save(directory / "roundtrips.npy", torch.cat(previews).numpy())
    np.savez(
        directory / "per_foreground.npz",
        indices=subset,
        **{k: v.numpy().reshape(-1, 2) for k, v in {**alpha, **color}.items()},
    )
    return dict(
        assets=len(labels), views=2, foreground_color=len(clean), oracle=oracle, metrics=scores
    )


if __name__ == "__main__":
    prepare()
