"""Frozen native codecs and the ordered, screened data roots used by AR13."""

from pathlib import Path

import torch

from stdev.paths import BENCHMARK_DATA_DIRECTORY, TRAINING_DATA_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import TEACHER
from stdev.pipelines.ayvae.rgb_source import SOURCES, decode_rgb, encode_rgb, load_rgb
from stdev.pipelines.ayvae.rgba_source import decode_source, encode_source, load_source
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE
from stdev.vaes.vae import VAE
from stdev.weights import weight_path

AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_recursive"
ORIGINAL = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae"
HOLDOUT = BENCHMARK_DATA_DIRECTORY / "taiga_holdout_4klsdb_1k"
TRAIN = TRAINING_DATA_DIRECTORY / "recursive_mix"
MIX = TRAINING_DATA_DIRECTORY / "taiga_mix"
ALL = ("flux2", *SOURCES, "qwen", "ming", "ay")
ANCHORS = ("h3image", "flux2", "wan21", "ay")


def filename(root: Path, name: str, size: int, variant: str = "") -> Path:
    return root / f"{name}_{size}{variant}.npy"


class Native:
    """Allow native decode and re-encode without gradients or a decoder update."""

    def __init__(self, name: str, training_cache: bool = False) -> None:
        self.name = name
        self.batched = None
        self.model: VAE
        if name in SOURCES:
            self.model = load_rgb(name)
            if name == "h3image" and training_cache:
                from stdev.vaes.minimax_h3_image_fast_encoder import BatchedTileH3Encoder

                torch.backends.cudnn.allow_tf32 = False
                self.batched = BatchedTileH3Encoder(
                    self.model, use_bfloat16=False, compile_encoder=False, tiles_per_call=32
                )
        elif name == "flux2":
            from stdev.vaes.flux_2_vae import Flux2VAE

            self.model = Flux2VAE(str(weight_path("flux2_vae").parent), dtype=torch.bfloat16)
        elif name in ("qwen", "ming"):
            self.model = load_source(name == "ming")
        elif name == "ay":
            self.model = SteppeRGBAVAE(TEACHER)
        else:
            raise KeyError(name)
        self.model.requires_grad_(False).eval()

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Straight unit RGB(A) [B,3 or 4,H,W] to native means [B,C,h,w], raw for Ay."""
        if self.batched is not None:
            return self.batched.encode(pixels[:, :3])
        if self.name in SOURCES:
            return encode_rgb(self.model, pixels[:, :3])
        if self.name == "flux2":
            return self.model.encode(pixels[:, :3])[:, :, 0]
        if pixels.shape[1] == 3:
            pixels = torch.cat([pixels, torch.ones_like(pixels[:, :1])], dim=1)
        if self.name == "ay":
            return self.model.encode_raw(pixels)[:, :, 0]
        return encode_source(self.model, pixels)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Native means [B,C,h,w] to straight RGB(A) [B,3 or 4,H,W] before clipping."""
        if self.name in SOURCES:
            return decode_rgb(self.model, codes)
        if self.name == "flux2":
            return self.model.decode(codes[:, :, None])
        if self.name == "ay":
            return self.model.decode_raw(codes[:, :, None])
        return decode_source(self.model, codes)
