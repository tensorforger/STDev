"""Evaluate short DiTs on opaque images and transparent layers with fixed pixel-space references."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from stdev.paths import BENCHMARK_CACHE_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from transparent import fid, network

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
from metrics import Evaluator, boundary, kernel_average, save_sheet

DATASET = "rgba_generation_v1"
CLASSES = ("text", "art", "cutout", "soft", "fur")
CACHE = BENCHMARK_CACHE_DIRECTORY / DATASET
FEATURES = CACHE / "holdout.pt"


def composite(rgba: torch.Tensor) -> torch.Tensor:
    """[B,H,W,4] byte RGBA to two black/white [B,2,3,H,W] byte composites."""
    color = rgba[:, :, :, :3].float()
    a = rgba[:, :, :, 3:].float() / 255
    premul = a * color
    return (
        torch.stack([premul, premul + (1 - a) * 255], dim=1)
        .round()
        .byte()
        .permute(0, 1, 4, 2, 3)
        .contiguous()
    )


def characteristics(alpha: torch.Tensor) -> torch.Tensor:
    """[N,H,W] byte opacity to [N,6] coverage, partial, interior, gradient and extreme-value areas."""
    a = alpha.float() / 255
    soft = (a >= 26 / 255) & (a <= 229 / 255)
    mass = a.mean((1, 2))
    edge = (a.diff(dim=1).abs().mean((1, 2)) + a.diff(dim=2).abs().mean((1, 2))) / 2
    interior = (
        -torch.nn.functional.max_pool2d(-torch.nn.functional.pad(a[:, None], (2, 2, 2, 2)), 5, 1)[
            :, 0
        ]
        > 0
    )
    return torch.stack(
        [
            mass,
            soft.float().mean((1, 2)),
            (soft & interior).float().mean((1, 2)),
            edge,
            (a == 0).float().mean((1, 2)),
            (a == 1).float().mean((1, 2)),
        ],
        1,
    )


@torch.no_grad()
def extract(rgba: torch.Tensor, labels: torch.Tensor, model: nn.Module) -> dict:
    """[N,H,W,4] host byte images and [N] classes to split Inception activations and alpha summaries."""
    render = []
    matte = []
    distribution = []
    for pixels, y in zip(rgba.split(64), labels.cpu().split(64), strict=True):
        batch = pixels.cuda()
        alpha = batch[:, :, :, 3]
        distribution.append(characteristics(alpha).cpu())
        matte.append(
            model(alpha[:, None].expand(-1, 3, -1, -1).contiguous()).reshape(-1, 2048).cpu()
        )
        if (y != 4).any():
            views = composite(batch[y != 4])
            render.append(model(views.flatten(0, 1)).reshape(-1, 2, 2048).cpu())
    return dict(
        matte=torch.cat(matte),
        render=torch.cat(render),
        properties=torch.cat(distribution),
        labels=labels.cpu(),
    )


def kid(reference: torch.Tensor, predicted: torch.Tensor) -> float:
    """Cubic-kernel unbiased sample statistic for two [N,2048] and [M,2048] feature sets."""
    a, b = reference.cuda(), predicted.cuda()
    return float(kernel_average(a, a, True) + kernel_average(b, b, True) - 2 * kernel_average(a, b))


def distribution(real: dict, predicted: dict) -> dict:
    """Compare marginal opacity distributions with normalized one-dimensional transport distances."""
    names = ("coverage", "mid", "interior", "variation", "empty", "solid")
    result = {}
    for i, category in enumerate((*CLASSES, "all")):
        x = real["properties"]
        y = predicted["properties"]
        if category != "all":
            x = x[real["labels"] == i]
            y = y[predicted["labels"] == i]
        quantiles = (torch.arange(1000).float() + 0.5) / 1000
        delta = (x.quantile(quantiles, dim=0) - y.quantile(quantiles, dim=0)).abs().mean(0)
        result[category] = dict(
            reference=dict(zip(names, x.mean(0).tolist())),
            predicted=dict(zip(names, y.mean(0).tolist())),
            wasserstein=dict(zip(names, delta.tolist())),
        )
    return result


def render_sheet(path: Path, rgba: torch.Tensor, labels: torch.Tensor, title: str) -> None:
    """Render fixed [N,128,128,4] byte samples by class with their predicted opacity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (5 * 278 + 20, 6 * 140 + 98), "#111f2e")
    text = ImageDraw.Draw(sheet)
    text.text((18, 10), title, font=ImageFont.truetype("DejaVuSans-Bold.ttf", 22), fill="#f3f6fa")
    text.text(
        (18, 44),
        "Each pair shows the same generated layer on a blue background and its alpha mask.",
        font=ImageFont.truetype("DejaVuSans.ttf", 16),
        fill="#bed4e0",
    )
    for col, name in enumerate(CLASSES):
        x = 18 + col * 278
        text.text(
            (x, 68),
            name.capitalize(),
            font=ImageFont.truetype("DejaVuSans-Bold.ttf", 17),
            fill="#79dcc2",
        )
        for row, index in enumerate(torch.where(labels.cpu() == col)[0][:6]):
            image = Image.fromarray(rgba[index].numpy())
            alpha = image.getchannel("A")
            y = 94 + row * 140
            sheet.paste((61, 113, 159), (x, y, x + 128, y + 128))
            sheet.paste(image, (x, y), alpha)
            sheet.paste(alpha, (x + 130, y))
    sheet.save(path)


def evaluate_layers(real: dict, predicted: dict) -> dict:
    """One composite distribution for color-trusted assets, plus opacity metrics on all classes."""
    a, b = real["render"], predicted["render"]
    c, d = real["matte"], predicted["matte"]
    metrics = dict(
        fid=fid(a, b),
        kid=sum(kid(a[:, i], b[:, i]) for i in range(2)) / 2,
        alpha_fid=fid(c[:, None], d[:, None]),
        alpha_kid=kid(c, d),
        samples=len(d),
        color_samples=len(b),
        opacity=distribution(real, predicted),
    )
    metrics["class_kid"] = {}
    for i, name in enumerate(CLASSES[:-1]):
        left = real["labels"][real["labels"] != 4] == i
        right = predicted["labels"][predicted["labels"] != 4] == i
        metrics["class_kid"][name] = sum(kid(a[left, j], b[right, j]) for j in range(2)) / 2
    return metrics


@torch.no_grad()
def evaluate_photos(
    rgba: torch.Tensor, classes: torch.Tensor, output: Path, sheet: Path, tag: str
) -> dict:
    """Compare [N,H,W,4] host byte outputs and [N] class labels to the AR09 photo reference."""
    source = rgba[:, :, :, :3].contiguous()
    evaluator = Evaluator()
    for chunk in source.split(64):
        evaluator.update(chunk.cuda().permute(0, 3, 1, 2).float() / 255)
    result = evaluator.compute(classes.cuda(), output)
    result.update(boundary(source))
    alpha = rgba[:, :, :, 3].float() / 255
    result.update(
        leakage=float((1 - alpha).mean()),
        worst_leakage=float(1 - alpha.min()),
        transparent_fraction=float((alpha < 0.99).float().mean()),
    )
    save_sheet(
        sheet,
        source,
        classes.cpu(),
        f"AR10   /   {tag}     ·     generation FID {result['fid']:.2f}",
        rows=4,
    )
    return result


@torch.no_grad()
def evaluation_reference(folder: Path) -> dict:
    """Cache only the canonical two views per held-out asset."""
    metadata = json.loads((folder / "manifest.json").read_text())
    if FEATURES.exists():
        record = torch.load(FEATURES, map_location="cpu", weights_only=True)
        assert metadata["sha256"] == record["sha256"]
        return record
    CACHE.mkdir(exist_ok=True, parents=True)
    data = np.load(folder / "rgba.npy", mmap_mode="c").reshape(-1, 128, 128, 4)
    labels = torch.from_numpy(np.load(folder / "labels.npy")).repeat(2)
    assert len(labels) == len(data) == 2368
    model = network("cuda")
    record = extract(torch.from_numpy(data), labels, model)
    record["sha256"] = metadata["sha256"]
    path = FEATURES.with_suffix(".tmp")
    torch.save(record, path)
    path.replace(FEATURES)
    return record


@torch.no_grad()
def training_reference(real: dict, folder: Path) -> dict:
    """Compare real training samples with the test distribution at equal counts and classes."""
    metadata = json.loads((folder / "manifest.json").read_text())
    path = CACHE / "training-reference.json"
    if path.exists():
        records = json.loads(path.read_text())
        assert records["test"] == real["sha256"] and records["train"] == metadata["sha256"]
        return records
    records = dict(test=real["sha256"], train=metadata["sha256"], seed=6142, conditions={})
    generator = np.random.default_rng(records["seed"])
    samples = np.load(folder / "rgba.npy", mmap_mode="c")
    names = np.load(folder / "labels.npy")
    classes = real["labels"].numpy()
    assert np.array_equal(classes[:1184], classes[1184:])
    model = network("cuda")
    for mode in ("paired", "independent"):
        targets = classes[:1184] if mode == "paired" else classes
        indices = np.empty(len(targets), dtype=np.int64)
        for label in np.unique(targets):
            group = np.where(targets == label)[0]
            choices = np.where(names == label)[0]
            indices[group] = generator.choice(choices, len(group), replace=False)
        if mode == "paired":
            values = samples[:2, indices].reshape(-1, 128, 128, 4)
        else:
            values = samples[generator.integers(4, size=len(indices)), indices]
        assert len(values) == len(classes)
        features = extract(torch.from_numpy(values), torch.from_numpy(classes), model)
        results = evaluate_layers(real, features)
        records["conditions"][mode] = results
        print("training layers", mode, results["fid"], results["alpha_fid"], flush=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, indent=2, allow_nan=False))
    temporary.replace(path)
    return records


if __name__ == "__main__":
    from stdev.paths import BENCHMARK_DATA_DIRECTORY, TRAINING_DATA_DIRECTORY

    if sys.argv[1:] == ["--photos"]:
        from metrics import prepare_reference

        prepare_reference()
    else:
        assert len(sys.argv) == 1
        heldout = evaluation_reference(BENCHMARK_DATA_DIRECTORY / DATASET)
        training_reference(heldout, TRAINING_DATA_DIRECTORY / DATASET)
        print(heldout["sha256"], flush=True)
