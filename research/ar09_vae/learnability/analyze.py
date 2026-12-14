"""Inspect generated neighbors and measure paired KID and accuracy uncertainty."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    DISPLAY,
    IMAGES,
    MINUTES,
    NUM_TRAIN,
    RESULTS,
    TRAIN,
    VAE_NAMES,
    VALIDATION,
    labels,
    pixels,
    write_json,
)
from metrics import FEATURES, kernel_average


def conditional_kid(fake: torch.Tensor, real: torch.Tensor) -> tuple[float, torch.Tensor]:
    """[N,D] generated and [M,D] fixed real features to variable part of KID and [N] pseudovalues."""
    n = len(fake)
    self_kernel = (fake @ fake.T / fake.shape[1] + 1).pow(3)
    self_kernel.fill_diagonal_(0)
    row_sum = self_kernel.sum(1, dtype=torch.float64)
    cross = (fake @ real.T / fake.shape[1] + 1).pow(3).mean(1, dtype=torch.float64)
    estimate = row_sum.sum() / (n * (n - 1)) - 2 * cross.mean()
    leave_one = (row_sum.sum() - 2 * row_sum) / ((n - 1) * (n - 2)) - 2 * (cross.sum() - cross) / (
        n - 1
    )
    return float(estimate), n * estimate - (n - 1) * leave_one


def standard_error(paired: torch.Tensor, classes: torch.Tensor) -> float:
    """[N] paired generation pseudovalues and [N] classes to SE with fixed class counts."""
    variance = 0.0
    for category in range(10):
        subset = paired[classes == category]
        variance += len(subset) * float(subset.var())
    return variance**0.5 / len(paired)


def correct_labels(group: dict, centers: torch.Tensor, accuracy: float) -> torch.Tensor:
    """Return correctness [N] for saved labels and features [N,D] with class centers [10,D]."""
    labels = group["labels"]
    predictions = group.get("predictions")
    if predictions is None:
        features = group["features"]
        predictions = (features.double() @ centers.double().T).argmax(1)
        if int((predictions == labels).sum()) != round(accuracy * len(labels)):
            predictions = (features @ centers.T).argmax(1)
    assert predictions.shape == labels.shape
    correct = (predictions == labels).double()
    assert abs(float(correct.mean()) - accuracy) < 1e-5
    return correct


def top_matches(features: torch.Tensor, unit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N,2048] and [4*9469,2048] unit training vectors to [N] cosine values and indices."""
    best = [(functional.normalize(part, dim=1) @ unit.T).max(1) for part in features.split(256)]
    return torch.cat([x.values for x in best]), torch.cat([x.indices for x in best])


def retrieval(
    name: str, features: torch.Tensor, unit: torch.Tensor, canvas: Image.Image, offset: int
) -> dict:
    """Add nearest pairs from [N,2048] query and [37876,2048] training features to the sheet."""
    if name == "real":
        inputs = pixels(VALIDATION)[0]
    else:
        inputs = np.load(RESULTS / name / "samples.npy", mmap_mode="r")
    training = pixels(TRAIN)
    scores, closest = top_matches(features, unit)
    selected, used = [], set()
    for index in scores.argsort(descending=True).tolist():
        item = int(closest[index]) % NUM_TRAIN
        if item not in used:
            used.add(item)
            selected.append(index)
        if len(selected) == 6:
            break
    pen = ImageDraw.Draw(canvas)
    normal = ImageFont.truetype("DejaVuSans.ttf", 14)
    small = ImageFont.truetype("DejaVuSans.ttf", 13)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    title = DISPLAY.get(name, "Real validation").partition(" · ")
    pen.text((14, offset + 27), title[0], font=bold, fill="#23304E")
    pen.text((14, offset + 57), title[-1], font=normal, fill="#23304E")
    pen.text((14, offset + 99), f"Mean  {float(scores.mean()):.3f}", font=normal, fill="#365064")
    pen.text(
        (14, offset + 121),
        f"P95     {float(scores.quantile(0.95)):.3f}",
        font=normal,
        fill="#365064",
    )
    pairs = []
    for column, index in enumerate(selected):
        x = 183 + column * 276
        view, item = divmod(int(closest[index]), NUM_TRAIN)
        canvas.paste(Image.fromarray(inputs[index]), (x, offset + 21))
        canvas.paste(Image.fromarray(training[view, item]), (x + 132, offset + 21))
        pen.text(
            (x, offset),
            f"#{index}    /    cosine {float(scores[index]):.3f}    /    {item} v{view}",
            font=small,
            fill="#23304E",
        )
        pairs.append(dict(image=index, train_image=item, view=view, cosine=float(scores[index])))
    return dict(
        pairs=pairs,
        mean=float(scores.mean()),
        p95=float(scores.quantile(0.95)),
        p99=float(scores.quantile(0.99)),
        above_09=int((scores > 0.9).sum()),
        unique_training_images=int(len((closest % NUM_TRAIN).unique())),
    )


def main() -> None:
    cache = torch.load(FEATURES, map_location="cpu", weights_only=True)
    canvas = Image.new("RGB", (1840, 917), "#F3F7F9")
    pen = ImageDraw.Draw(canvas)
    pen.text(
        (14, 12),
        "Closest matches in the training set",
        font=ImageFont.truetype("DejaVuSans-Bold.ttf", 24),
        fill="#23304E",
    )
    pen.text(
        (14, 49),
        "Left image of each pair is held out or generated at 30 minutes. Right image is its closest training view. "
        "Six highest cosine similarities per group, with distinct training photos.",
        font=ImageFont.truetype("DejaVuSans.ttf", 16),
        fill="#365064",
    )
    real = cache["real"]
    real_self = float(kernel_average(real, real, True))
    unit = cache["train_unit"]
    closest = {"real": retrieval("real", real, unit, canvas, 88)}
    target = labels(VALIDATION)[
        torch.randperm(len(real), generator=torch.Generator().manual_seed(710))
    ]
    metrics = {
        name: json.loads((RESULTS / name / "metrics.json").read_text()) for name in VAE_NAMES
    }
    estimates, accuracy = {}, {}
    for step, minute in enumerate(MINUTES):
        paired, correct = {}, {}
        for index, name in enumerate(VAE_NAMES):
            group = torch.load(
                RESULTS / name / f"{minute:02d}min_features.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert torch.equal(target, group["labels"])
            fake = group["features"]
            estimate, values = conditional_kid(fake, real)
            assert abs(float(values.mean()) - estimate) < 1e-8
            match = metrics[name]["points"][step]
            assert match["minute"] == minute and abs(match["kid"] - (estimate + real_self)) < 2e-6
            paired[name] = values
            correct[name] = correct_labels(group, cache["centers"], match["class_accuracy"])
            if minute == MINUTES[-1]:
                result = retrieval(name, fake, unit, canvas, 88 + (index + 1) * 165)
                assert abs(result["mean"] - match["nearest_cosine"]) < 1e-5
                closest[name] = result
        estimates[minute] = {}
        accuracy[minute] = {}
        for name in VAE_NAMES[1:]:
            delta = paired[name] - paired[VAE_NAMES[0]]
            estimates[minute][name] = dict(
                delta=float(delta.mean()), se=standard_error(delta, target)
            )
            hit_change = correct[name] - correct[VAE_NAMES[0]]
            accuracy[minute][name] = dict(
                delta=float(hit_change.mean()), se=standard_error(hit_change, target)
            )
        print(minute, estimates[minute], flush=True)
    canvas.save(IMAGES / "dit-neighbors.png")
    write_json(
        RESULTS / "diagnostics.json",
        dict(
            reference=VAE_NAMES[0],
            closest=closest,
            conditional_kid=estimates,
            conditional_accuracy=accuracy,
        ),
    )
    for name, result in closest.items():
        print(name, result["above_09"], result["pairs"][0], flush=True)


if __name__ == "__main__":
    main()
