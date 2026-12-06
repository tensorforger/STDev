"""Shared locations of the FLUX.2 small decoder analysis: ComfyUI checkout, intermediate files, third-party clones."""
from pathlib import Path

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    REPOSITORY_ROOT,
    SOURCES_DIRECTORY,
)

COMFY = str(Path.home() / "comfyui")
ANALYSIS_DIRECTORY = ANALYSIS_OUTPUTS_DIRECTORY / "flux2_small_decoder"
THIRD_PARTY_DIRECTORY = DEV_DIRECTORY / "flux2_small_vae" / "third_party"
ROOT = str(REPOSITORY_ROOT)

__all__ = ["ANALYSIS_DIRECTORY", "COMFY", "ROOT", "SOURCES_DIRECTORY", "THIRD_PARTY_DIRECTORY"]
