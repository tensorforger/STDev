"""Identify the CPU continuations of 0131 separately from timed AR09 VAE runs."""

import hashlib
import json
from pathlib import Path

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    research_run_directory,
)

PARENT = "0131"
TRIALS = {
    "lateRaw": "raw_0_0",
    "lateWeak": "weak_0_0",
    "lateRawP": "raw_10_0",
    "lateWeakP": "weak_10_0",
    "lateGram": "weak_0_0_texture",
    "lateGramP": "weak_10_0_texture",
    "lateLow": "weak_2_0",
    "lateHalf": "weak_5_0",
    "lateRatioHalf": "weak_5_0_relative",
    "lateRatio": "weak_10_0_relative",
    "lateRatioDouble": "weak_20_0_relative",
    "lateGramRatio": "weak_10_0_texture_relative",
    "lateRawRatio": "raw_10_0_relative",
    "lateFixed": "decoder_0_0",
    "lateFixedP": "decoder_10_0",
    "lateFixedRatio": "decoder_10_0_relative",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint(name: str) -> Path:
    """Verify the original and CPU-tuned state hashes before preparing a new DiT dataset."""
    if name not in TRIALS:
        raise ValueError(f"Unknown continuation {name}")
    tag = TRIALS[name]
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "late_phase"
    metadata = json.loads((folder / f"{tag}.json").read_text())
    parent = research_run_directory("ar09_vae", "run_" + PARENT) / "checkpoints" / "model.pt"
    assert metadata["name"] == PARENT and metadata["weights"] == sha256(parent)
    path = DEV_DIRECTORY / "ar09_vae" / "decoder_pilot" / f"joint_{tag}.pt"
    assert metadata["checkpoint"] == sha256(path)
    assert metadata["points"][-1]["step"] == 1024
    return path


def model(name: str, device: str = "cuda") -> torch.nn.Module:
    """Load the original architecture and the corresponding local pilot weights."""
    path = checkpoint(name)
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{PARENT}.py")
    vae = run.build()
    vae.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return (
        vae.to(device=device, dtype=torch.bfloat16, memory_format=torch.channels_last)
        .eval()
        .requires_grad_(False)
    )
