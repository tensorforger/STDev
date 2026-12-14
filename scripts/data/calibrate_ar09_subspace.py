"""Fit KVAE channel projections for partial alignment using only screened 4KLSDB crops."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from calibrate_ar09_teacher import encode, load_images, patches, root

DESTINATION = TRAINING_DATA_DIRECTORY / "ar09_kvae_calibration" / "subspace.pt"
EVALUATION = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "subspace.pt"


def pixel_rows(images: torch.Tensor) -> torch.Tensor:
    """CPU fp32 RGB [N,3,256,256] on [-1,1] to fp64 rows [1024N,192] of non-overlapping patches."""
    data = functional.pixel_unshuffle(images, 8)
    return data.movedim(1, -1).reshape(-1, 192).double()


def fit(images: torch.Tensor, raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """RGB [N,3,256,256] and KVAE means [N,32,32,32] to whitened projections [32,32] and offsets."""
    codes = patches(raw, 1)
    center = codes.mean(0)
    codes = codes - center
    covariance = codes.T @ codes / len(codes)
    white = root(covariance, True)
    features = codes @ white
    pixels = pixel_rows(images)
    pixels -= pixels.mean(0)
    normal = pixels.T @ pixels / len(pixels)
    cross = pixels.T @ features / len(pixels)
    mapping = torch.linalg.solve(normal + torch.eye(192, dtype=normal.dtype) * 1e-6, cross)
    prediction = pixels @ mapping
    image_means = features.view(len(raw), 1024, 32).mean(1)
    residual_means = (features - prediction).view(len(raw), 1024, 32).mean(1)
    matrices = {
        "between": image_means.T @ image_means / len(raw),
        "residual": residual_means.T @ residual_means / len(raw),
        "pixels": prediction.T @ prediction / len(prediction),
    }
    results = {"center": center.float()}
    for name, matrix in matrices.items():
        _, vectors = torch.linalg.eigh(matrix)
        ordered = white @ vectors.flip(1)
        signs = ordered[ordered.abs().argmax(0), torch.arange(32)].sign()
        ordered *= signs
        torch.testing.assert_close(
            ordered.T @ covariance @ ordered, torch.eye(32, dtype=torch.float64), rtol=0, atol=1e-9
        )
        results[name] = ordered.float().contiguous()
    return results


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


@torch.inference_mode()
def main() -> None:
    indices = np.linspace(0, 49690, 162).round().astype(int)[1:-1]
    assert not np.isin(indices, [24680, 26573, 28922, 33187, 34421, 42983, 49510]).any()
    held = torch.arange(len(indices)) % 5 == 2
    rgb = (2 * load_images("4klsdb", 162, 256)[1:-1] - 1).contiguous(
        memory_format=torch.channels_last
    )
    raw = encode("kvae", rgb)
    parameters = fit(rgb[~held], raw[~held])
    assert int(held.sum()) == 32
    save(DESTINATION, dict(rows=indices[~held.numpy()].tolist(), **parameters))
    save(EVALUATION, dict(rows=indices.tolist(), held=held, raw=raw))
    print(DESTINATION, EVALUATION)


if __name__ == "__main__":
    main()
