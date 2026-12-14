"""Measure how much of the latent shift is shared across the three tuning strategies."""

import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import cache_file
from prepare import weights_digest
from response_controls import BASE, ROOT, SCRATCH, TRIALS, digest, read, write_json
from response_perturb import EXPERIMENT, codes, scales

TUNED = TRIALS[1:]


def products(changes: list[torch.Tensor]) -> torch.Tensor:
    """All image-wise scalar products [B,K,K] of K float changes [B,32,H,W] in original SD units."""
    matrix = torch.stack([x.reshape(len(x), -1) for x in changes], 1).double()
    return matrix @ matrix.transpose(1, 2) / matrix.shape[-1]


def summary(grams: torch.Tensor) -> dict:
    """Reduce [B,K,K] per-image moments to pooled RMS and cosine between changes."""
    avg = grams.mean(0)
    rms = avg.diag().sqrt()
    cos = avg / (rms[None, :] * rms[:, None])
    return dict(rms=rms.tolist(), cosines=cos.tolist(), count=len(grams))


def imagenette() -> dict:
    groups = [
        torch.load(cache_file(n), map_location="cpu", weights_only=True, mmap=True)
        for n in (BASE, *TUNED)
    ]
    for name, data in zip((BASE, *TUNED), groups, strict=True):
        assert data["vae"] == name and data["weights_sha256"] == weights_digest(name)
        assert data["dataset_sha256"] == groups[0]["dataset_sha256"]
        assert data["validation"].shape == (3925, 32, 16, 16)
    raw = []
    trained = []
    for start in range(0, 3925, 64):
        points = [g["validation"][start : start + 64].float() for g in groups]
        normalized = [
            (x - g["center"]) / g["deviation"] for x, g in zip(points, groups, strict=True)
        ]
        raw.append(products([(x - points[0]) / groups[0]["deviation"] for x in points[1:]]))
        trained.append(products([x - normalized[0] for x in normalized[1:]]))
    return dict(raw=summary(torch.cat(raw)), standardized=summary(torch.cat(trained)))


def predictions() -> dict:
    original = codes(EXPERIMENT)
    high = torch.from_numpy(EXPERIMENT.maps(True)[0])
    _, spread, _ = scales(EXPERIMENT.statistics(), "cpu")
    manifests = [read(ROOT / "alternate_condition" / n / "manifest.json") for n in TUNED]
    assert all(
        m["settings"]["conditioning_encoder"] == n for n, m in zip(TUNED, manifests, strict=True)
    )
    by_image = []
    for i in range(125):
        region = slice(i * 8, (i + 1) * 8)
        prior = original[region]
        changes = []
        for n, m in zip(TUNED, manifests, strict=True):
            path = SCRATCH / "alternate_condition" / n / f"{i:04d}.pt"
            assert digest(path) == m["files"][i]
            prediction = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            changes.append((prediction - prior) / spread)
        by_image.append(products([*changes, (high[region] - prior) / spread]))
    rows = torch.cat(by_image)
    result = summary(rows)
    effects = {}
    for i, n in enumerate(TUNED):
        ref = read(ROOT / "conditioned" / n / "per_image.json")
        np.testing.assert_allclose(
            rows[:, i, i].numpy(), ref["prediction_change"], rtol=2e-6, atol=1e-8
        )
        mse = rows[:, i, i] + rows[:, -1, -1] - 2 * rows[:, i, -1]
        np.testing.assert_allclose(
            mse.numpy(), ref["standardized_latent_mse_hr"], rtol=2e-6, atol=1e-8
        )
        effects[n] = dict(
            ref_mse=float(rows[:, -1, -1].mean()),
            predicted_mse=float(mse.mean()),
            improved_images=int((mse < rows[:, -1, -1]).sum()),
            difference=float((mse - rows[:, -1, -1]).mean()),
        )
    return dict(**result, effects=effects)


if __name__ == "__main__":
    assert not torch.cuda.is_available()
    result = dict(names=TUNED, imagenette=imagenette(), steppe=predictions())
    write_json(ROOT / "overlap.json", result)
    for name, group in (
        ("encoded", result["imagenette"]["raw"]),
        ("normalized", result["imagenette"]["standardized"]),
        ("predicted", result["steppe"]),
    ):
        print(name, np.round(group["rms"], 5), np.round(group["cosines"], 5))
    print(result["steppe"]["effects"])
