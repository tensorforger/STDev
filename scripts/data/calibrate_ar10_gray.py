"""Fit nested grayscale latent directions from the AR10 training layers and frozen local 0133."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY, research_run_directory

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from interface import TRAIN, LocalKVAE

DESTINATION = TRAINING_DATA_DIRECTORY / "ar10_gray_0133"
GROUPS = ("text", "art", "cutout", "soft", "effects", "fur")


def signature(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources() -> tuple[torch.Tensor, dict]:
    """Collect [416,1,256,256] unsigned byte opacity planes from training and constant controls."""
    source = np.load(TRAIN / "rgba.npy", mmap_mode="r")
    assets = json.loads((TRAIN / "manifest.json").read_text())["assets"]
    labels = np.array([r["kind"] for r in assets])
    rng = np.random.default_rng(10815)
    subjects = np.concatenate(
        [rng.choice(np.flatnonzero(labels == key), 64, replace=False) for key in GROUPS]
    )
    views = rng.integers(4, size=len(subjects))
    planes = source[subjects, views, :, :, 3]
    alpha = np.concatenate((planes, np.zeros_like(planes[:16]), np.full_like(planes[:16], 255)))
    return torch.from_numpy(alpha)[:, None], dict(
        manifest=signature(TRAIN / "manifest.json"),
        subjects=subjects.tolist(),
        views=views.tolist(),
        zero=16,
        one=16,
        alpha=hashlib.sha256(alpha.tobytes()).hexdigest(),
    )


def spectrum(matrix: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return row-orthonormal directions and eigenvalues in descending order for a [32,32] PSD matrix."""
    values, basis = torch.linalg.eigh(matrix)
    basis = basis.T.flip(0)
    basis = basis * basis.gather(1, basis.abs().argmax(1, keepdim=True)).sign()
    values = values.flip(0)
    torch.testing.assert_close(basis @ basis.T, torch.eye(32, dtype=basis.dtype))
    return dict(basis=basis.float(), values=values, fraction=values.cumsum(0) / values.sum())


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(14)
    DESTINATION.mkdir(exist_ok=True, parents=True)
    file = DESTINATION / "basis.pt"
    assert not file.exists()
    alpha, manifest = sources()
    weights = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    model = LocalKVAE().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(weights, mmap=True, weights_only=True, map_location="cpu"))
    manifest["weights"] = signature(weights)
    points = []
    for batch in alpha.split(4):
        image = (
            (batch.float() / 127.5 - 1)
            .expand(-1, 3, -1, -1)
            .contiguous(memory_format=torch.channels_last)
        )
        m, v = model.posterior(image)
        points.append(torch.cat((m, v), 1).permute(0, 2, 3, 1).reshape(-1, 64))
    values = torch.cat(points).double()
    assert values.isfinite().all() and len(values) == len(alpha) * 32 * 32
    means, var = values.chunk(2, dim=1)
    center = means.mean(0)
    raw = spectrum(means.T @ means / len(means))
    centered = spectrum(torch.cov(means.T))
    for name, item in [("raw", raw), ("centered", centered)]:
        matrix = item["basis"].double().square()
        item["bias_correction"] = ((var.exp() @ matrix.T).log() - var @ matrix.T).mean(0).float()
        print(
            name,
            "fraction explained",
            [(k, round(float(item["fraction"][k - 1]), 5)) for k in (4, 8, 12, 16, 24, 32)],
            flush=True,
        )
    torch.save(
        dict(raw=raw, centered=centered, center=center.float(), weights=manifest["weights"]),
        file.with_suffix(".tmp"),
    )
    file.with_suffix(".tmp").replace(file)
    manifest.update(
        sha256=signature(file),
        count=len(alpha),
        cells=len(means),
        average_kl=float((0.5 * (means.square() + var.exp() - var - 1)).mean()),
    )
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        manifest["count"], manifest["cells"], manifest["average_kl"], manifest["sha256"], flush=True
    )


if __name__ == "__main__":
    main()
