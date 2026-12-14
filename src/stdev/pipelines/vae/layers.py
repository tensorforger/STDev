"""Identify the disjoint AR10 subject splits and parent-specific grayscale calibration."""

import json
from pathlib import Path

import numpy as np
import torch

from stdev.paths import BENCHMARK_DATA_DIRECTORY, TRAINING_DATA_DIRECTORY
from stdev.pipelines.vae.model import verify_file

TRAIN = TRAINING_DATA_DIRECTORY / "rgba_layers_v1"
TEST = BENCHMARK_DATA_DIRECTORY / "rgba_layers_v1"
TRAIN_MANIFEST = "84fde1db9e710b094c2b6fa613d282cd2f48a7a90e6d7997574eba35dc8bf6b4"
TRAIN_PIXELS = "0dbd7c1783a52b23eb3f97dd52d0719499847b6872bb33b3de439a9e687e4304"
TEST_MANIFEST = "3692bb735a86387098e5acbdbca2bede37e22e5501c53c6bbac616d206bbdf8d"
TEST_PIXELS = "5490d0d846d96e3d3fc8120b7433021d6c960b7105f4fbc7f0af57cc082f09e6"
KINDS = ("text", "art", "cutout", "soft", "effects", "fur")
PROPORTIONS = (0.25, 0.18, 0.12, 0.15, 0.05, 0.25)


def check_layers() -> None:
    for folder, manifest, pixels in (
        (TRAIN, TRAIN_MANIFEST, TRAIN_PIXELS),
        (TEST, TEST_MANIFEST, TEST_PIXELS),
    ):
        verify_file(folder / "manifest.json", manifest)
        verify_file(folder / "rgba.npy", pixels)


def groups() -> list[np.ndarray]:
    """Per-category indices into the training split only."""
    assets = json.loads((TRAIN / "manifest.json").read_text())["assets"]
    labels = np.array([asset["kind"] for asset in assets])
    indices = [np.flatnonzero(labels == kind) for kind in KINDS]
    if sum(map(len, indices)) != len(assets):
        raise ValueError("Unexpected category in the AR10 training manifest")
    return indices


def calibration_directory(parent: dict) -> Path:
    return TRAINING_DATA_DIRECTORY / "vae_alpha_calibration" / parent["sha256"] / TRAIN_MANIFEST


def calibrated_basis(parent: dict) -> tuple[dict, str]:
    """Load verified FP32 orthonormal directions [32,32] and variance corrections [32]."""
    folder = calibration_directory(parent)
    manifest = json.loads((folder / "manifest.json").read_text())
    verify_file(TRAIN / "manifest.json", TRAIN_MANIFEST)
    if (manifest["manifest"], manifest["weights"], manifest["pixels"]) != (
        TRAIN_MANIFEST,
        parent["sha256"],
        TRAIN_PIXELS,
    ):
        raise ValueError("Wrong alpha calibration provenance")
    verify_file(folder / "basis.pt", manifest["sha256"])
    payload = torch.load(folder / "basis.pt", map_location="cpu", weights_only=True)
    if payload["weights"] != parent["sha256"] or manifest["cells"] != 425984:
        raise ValueError("Incompatible alpha projection")
    matrix = payload["raw"]["basis"]
    torch.testing.assert_close(matrix @ matrix.T, torch.eye(32))
    return payload["raw"], manifest["sha256"]
