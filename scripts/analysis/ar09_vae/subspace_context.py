"""Check whether KVAE directions recover more pixel detail using a neighborhood of codes."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from teacher_subspace import (
    DESTINATION,
    EVALUATION,
    fit,
    load_images,
    patches,
    patches_without_mean,
    pixel_rows,
    write_json,
)

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "subspace_context.json"


def blocks(values: torch.Tensor, size: int) -> torch.Tensor:
    """CPU fp64 codes [B,C,32,32] to rows [B*1024,C*size²] with replicated edges."""
    data = values
    if size != 1:
        data = functional.pad(values, (size // 2,) * 4, mode="replicate")
        data = data.unfold(2, size, 1).unfold(3, size, 1)
        return data.permute(0, 2, 3, 1, 4, 5).reshape(-1, values.shape[1] * size**2)
    return data.movedim(1, -1).reshape(-1, values.shape[1])


def score(errors: torch.Tensor, null: torch.Tensor) -> dict:
    """Squared prediction error and train-mean baseline per test photograph, each [32] fp64."""
    assert errors.shape == null.shape == (32,)
    draw = np.random.default_rng(4137).integers(0, len(errors), size=(5000, len(errors)))
    fraction = 1 - errors.numpy()[draw].sum(1) / null.numpy()[draw].sum(1)
    return dict(
        reduction=float(1 - errors.sum() / null.sum()),
        interval=np.quantile(fraction, [0.025, 0.975]).tolist(),
        improved=int((errors < null).sum()),
        errors=errors.tolist(),
        null=null.tolist(),
    )


def measure(codes: torch.Tensor, rgb: torch.Tensor, held: torch.Tensor, size: int) -> dict:
    """Fp64 [160,C,32,32] codes, RGB [160,3,256,256] on [-1,1] and test mask [160]."""
    target = pixel_rows(rgb[~held])
    center = target.mean(0)
    design = blocks(codes[~held], size)
    mean = design.mean(0)
    design -= mean
    regularizer = torch.eye(design.shape[1], dtype=torch.float64) * (1e-5 * len(design))
    mapping = torch.linalg.solve(design.T @ design + regularizer, design.T @ (target - center))
    del design
    test = pixel_rows(rgb[held])
    predicted = (blocks(codes[held], size) - mean) @ mapping + center
    record = {}
    for mode in ("full", "detail"):
        error = test - predicted
        null = test - center
        if mode == "detail":
            error, null = patches_without_mean(error), patches_without_mean(null)
        record[mode] = score(
            error.square().reshape(len(rgb[held]), -1).sum(1),
            null.square().reshape(len(rgb[held]), -1).sum(1),
        )
    return record


def overlap(images: torch.Tensor, raw: torch.Tensor, transform: torch.Tensor) -> dict:
    """Principal-angle overlap of projections from split training RGB [128,3,256,256] and codes [128,32,32,32]."""
    order = torch.randperm(len(raw), generator=torch.Generator().manual_seed(74))
    halves = [fit(images[index], raw[index]) for index in order.chunk(2)]
    data = patches(raw, 1)
    data -= data.mean(0)
    root = torch.linalg.cholesky(data.T @ data / len(data)).T
    bases = [half["pixels"].double() for half in halves] + [transform]
    stability = {}
    for width in (8, 12, 16, 20, 24):
        bases_q = [torch.linalg.qr(root @ matrix[:, -width:])[0] for matrix in bases]
        correlations = torch.linalg.svdvals(bases_q[0].T @ bases_q[1])
        entry = dict(overlap=float(correlations.square().mean()), canonical=correlations.tolist())
        entry["full"] = [float((sub.T @ bases_q[2]).square().sum() / width) for sub in bases_q[:2]]
        stability[width] = entry
    return stability


@torch.inference_mode()
def main() -> None:
    cache = torch.load(EVALUATION, weights_only=True, map_location="cpu")
    projection = torch.load(DESTINATION, weights_only=True, map_location="cpu")
    held, raw = cache["held"], cache["raw"]
    assert np.asarray(cache["rows"])[~held.numpy()].tolist() == projection["rows"]
    matrix = projection["pixels"].double()
    rgb = 2 * load_images("4klsdb", 162, 256)[1:-1] - 1
    stability = overlap(rgb[~held], raw[~held], matrix)
    print("Subspace overlap", {k: round(v["overlap"], 4) for k, v in stability.items()}, flush=True)
    projected = ((raw.double().movedim(1, -1) - projection["center"]) @ matrix).movedim(-1, 1)
    random = torch.Generator().manual_seed(12154)
    basis = torch.linalg.qr(torch.randn(32, 32, generator=random, dtype=torch.float64))[0]
    control = (projected.movedim(1, -1) @ basis[:, :16]).movedim(-1, 1)
    choices = {
        "all": projected,
        "random16": control,
        "first16": projected[:, :16],
        "last16": projected[:, -16:],
        "first8": projected[:, :8],
        "last24": projected[:, -24:],
    }
    results = {}
    print("Group, kernel, RGB reduction, within-patch reduction and bootstrap interval", flush=True)
    for size in (1, 3):
        for label, inputs in choices.items():
            record = measure(inputs, rgb, held, size)
            results[f"{label}_{size}"] = record
            print(
                label,
                size,
                *(
                    round(x, 5)
                    for x in [
                        record["full"]["reduction"],
                        record["detail"]["reduction"],
                        *record["detail"]["interval"],
                    ]
                ),
                flush=True,
            )
    write_json(OUTPUT, dict(results=results, stability=stability))


if __name__ == "__main__":
    main()
