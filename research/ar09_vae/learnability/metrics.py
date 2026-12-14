"""Image-space generation metrics with one common held-out Inception reference."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from common import CACHE, SAMPLES, TRAIN, VALIDATION, VIEWS, labels, pixels, rgb, write_json
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional

from stdev.benchmark.fid import FIDEvaluator, FIDReference
from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from seams import gradient_profile

FEATURES = CACHE / "features.pt"
STATS = CACHE / "fid_val_3925.pt"
REFERENCE = CACHE / "reference.json"


def boundary(views: torch.Tensor) -> dict:
    """CPU RGB [N,H,W,3] bytes in [0,255] to stride-eight RGB difference statistics."""
    energies = torch.cat(
        [gradient_profile(batch.permute(0, 3, 1, 2).float() / 255, 8) for batch in views.split(64)]
    ).double()
    mean = energies.mean(0)
    ratios = (energies[:, 0] / energies[:, 1:].mean(1).clamp_min(1e-12)).sqrt()
    return dict(
        boundary_ratio=float((mean[0] / mean[1:].mean()).sqrt()),
        boundary_vs_midpoint=float((mean[0] / mean[4]).sqrt()),
        boundary_p95=float(ratios.quantile(0.95)),
        phase_rms=mean.sqrt().tolist(),
    )


def metric() -> FIDEvaluator:
    return FIDEvaluator(
        [
            FIDReference(
                name="fid", image_dir=str(VALIDATION / "ground_truth"), stats_path=str(STATS)
            )
        ],
        image_size=128,
        batch_size=96,
        num_workers=0,
    )


def kernel_average(x: torch.Tensor, y: torch.Tensor, same: bool = False) -> torch.Tensor:
    """Mean cubic feature kernel of [N,2048] and [M,2048] features, optionally off diagonal."""
    kernel = (x @ y.T / x.shape[1] + 1).pow(3)
    if same:
        return (kernel.sum(dtype=torch.float64) - kernel.diagonal().sum(dtype=torch.float64)) / (
            len(x) * (len(x) - 1)
        )
    return kernel.mean(dtype=torch.float64)


def nearest(features: torch.Tensor, training: torch.Tensor) -> torch.Tensor:
    """Inception features [N,2048] and unit training vectors [M,2048] to max cosine [N]."""
    return torch.cat(
        [(functional.normalize(batch, dim=1) @ training.T).amax(1) for batch in features.split(512)]
    )


def classify(features: torch.Tensor, target: torch.Tensor, centers: torch.Tensor) -> float:
    """[N,2048] features, [N] classes and [10,2048] class centers to nearest-center accuracy."""
    return float(((features @ centers.T).argmax(1) == target).float().mean())


@torch.no_grad()
def prepare_reference() -> None:
    if REFERENCE.exists() and FEATURES.exists() and STATS.exists():
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    evaluator = metric()
    inception = evaluator.metrics[None].inception

    def extract(folder: Path, view: int = 0) -> torch.Tensor:
        """Return [N,2048] Inception features of a fixed view."""
        values = pixels(folder)[view]
        return torch.cat(
            [
                inception(
                    torch.from_numpy(np.array(values[i : i + 96], copy=True))
                    .cuda()
                    .permute(0, 3, 1, 2)
                    .contiguous()
                ).reshape(-1, 2048)
                for i in range(0, len(values), 96)
            ]
        )

    train = extract(TRAIN)
    real = extract(VALIDATION)
    assert real.shape == (SAMPLES, 2048)
    torch.testing.assert_close(
        real.double().mean(0),
        evaluator.real_statistics["fid"]["real_features_sum"] / SAMPLES,
        rtol=0.0005,
        atol=0.00005,
    )
    train_classes = labels(TRAIN)
    classes = labels(VALIDATION)
    unit = functional.normalize(train, dim=1)
    centers = functional.normalize(
        torch.stack([unit[(train_classes == i).cuda()].mean(0) for i in range(10)]), dim=1
    )
    generator = torch.Generator().manual_seed(410)
    indices = []
    for category in range(10):
        candidates = torch.where(train_classes == category)[0]
        indices.append(
            candidates[
                torch.randperm(len(candidates), generator=generator)[
                    : int((classes == category).sum())
                ]
            ]
        )
    chosen = torch.cat(indices)
    assert torch.equal(train_classes[chosen], classes)
    images = pixels(TRAIN)[0]
    for subset in chosen.split(96):
        evaluator.update(rgb(images[subset.numpy()]).contiguous())
    comparison = evaluator.compute()
    unit = torch.cat(
        [unit] + [functional.normalize(extract(TRAIN, i), dim=1) for i in range(1, VIEWS)]
    )
    heldout_similarity = nearest(real, unit)
    record = dict(
        samples=SAMPLES,
        real_train_to_validation_fid=comparison["fid"],
        real_train_to_validation_kid=float(
            kernel_average(train[chosen], train[chosen], True)
            + kernel_average(real, real, True)
            - 2 * kernel_average(train[chosen], real)
        ),
        validation_accuracy=classify(real, classes.cuda(), centers),
        validation_nearest_cosine=float(heldout_similarity.mean()),
        validation_nearest_p95=float(heldout_similarity.quantile(0.95)),
        validation_above_09=float((heldout_similarity > 0.9).float().mean()),
        **boundary(torch.from_numpy(np.array(pixels(VALIDATION)[0], copy=True))),
    )
    temporary = FEATURES.with_suffix(".tmp")
    torch.save(dict(real=real.cpu(), centers=centers.cpu(), train_unit=unit.cpu()), temporary)
    temporary.replace(FEATURES)
    write_json(REFERENCE, record)
    print("reference", record, flush=True)


class Evaluator:
    def __init__(self) -> None:
        self.fid = metric()
        features = torch.load(FEATURES, map_location="cuda", weights_only=True)
        self.real = features["real"]
        self.real_self = kernel_average(self.real, self.real, True)
        self.unit = features["train_unit"]
        self.centers = features["centers"]
        self.parts = []
        self.hook = self.fid.metrics[None].inception.register_forward_hook(self.save_features)

    def save_features(self, layer: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        """Retain the same [B,2048] features used for FID."""
        self.parts.append(output.detach().reshape(-1, 2048))

    def update(self, images: torch.Tensor) -> None:
        """CUDA RGB float [B,3,128,128] in [0,1] to accumulated metrics."""
        self.fid.update(images.contiguous())

    def compute(self, classes: torch.Tensor, feature_path: Path | None = None) -> dict:
        """CUDA labels [N] corresponding to all generated images in order."""
        fake = torch.cat(self.parts)
        self.parts.clear()
        assert len(fake) == len(classes)
        if feature_path is not None:
            predictions = (fake @ self.centers.T).argmax(1)
            torch.save(
                dict(features=fake.cpu(), labels=classes.cpu(), predictions=predictions.cpu()),
                feature_path,
            )
        result = self.fid.compute()
        similarity = nearest(fake, self.unit)
        return dict(
            **result,
            samples=len(fake),
            kid=float(
                self.real_self
                + kernel_average(fake, fake, True)
                - 2 * kernel_average(fake, self.real)
            ),
            class_accuracy=classify(fake, classes, self.centers),
            nearest_cosine=float(similarity.mean()),
            nearest_p95=float(similarity.quantile(0.95)),
            above_09=float((similarity > 0.9).float().mean()),
        )


def save_sheet(
    path: Path, images: torch.Tensor, classes: torch.Tensor, title: str, rows: int = 4
) -> None:
    """CPU uint8 RGB [N,H,W,3] and labels [N] grouped by class into a PNG comparison."""
    names = json.loads((VALIDATION / "manifest.json").read_text())["classes"]
    assert images.dtype == torch.uint8 and len(images) == len(classes)
    size = 128
    width = 10 * size + 11 * 5
    canvas = Image.new("RGB", (width, 74 + rows * (size + 5)), "#101922")
    pen = ImageDraw.Draw(canvas)
    pen.text((9, 9), title, fill="#f3f6fa", font=ImageFont.truetype("DejaVuSans-Bold.ttf", 20))
    for col, name in enumerate(names):
        x = 5 + col * (size + 5)
        pen.text(
            (x + size / 2, 52),
            name,
            fill="#86e1ce",
            font=ImageFont.truetype("DejaVuSans.ttf", 13),
            anchor="mm",
        )
        for row, index in enumerate(torch.where(classes == col)[0][:rows]):
            canvas.paste(Image.fromarray(images[index].numpy()), (x, 74 + row * (size + 5)))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
