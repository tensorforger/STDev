from abc import ABC, abstractmethod

import torch


class Upscaler(ABC):
    """
    Self-contained high-level wrapper of a MiniMax-H3 video latent upscaler (autoresearch 8).
    Each run file implements this interface.

    Latents are normalized H3 video VAE latents [B, 24, T, H, W] (16x spatial compression, pixel frames 5 + 17n ->
    latent frames 2 + 5n). The task is 2x spatial and 2x frame rate: [B, 24, 7, h, w] (22 frames at 12 fps) ->
    [B, 24, 12, 2h, 2w] (39 frames at 24 fps, output frame k at input time k / 2). The benchmark uses h, w = 16, 16 and
    an off-size set with h, w = 9, 13 (not divisible by windows). No conditioning besides the latents; the benchmark
    always passes latents of the full VAE.
    """

    @abstractmethod
    def train(self, smoke_mode: bool = False) -> None:
        """
        Trains and saves the weights. In smoke_mode returns after a few training steps.
        """

    @abstractmethod
    def prepare_to_benchmark(self) -> None:
        """
        Loads the saved weights in eager mode. May be called several times by the benchmark.
        """

    @abstractmethod
    def compile(self) -> None:
        """
        Compiles the model with torch.compile. Called after prepare_to_benchmark().
        """

    @abstractmethod
    def upscale(self, latents: torch.Tensor, output_frames: int) -> torch.Tensor:
        """
        args:
            latents: [B, 24, T_in, h, w], dtype = float32 (or float16, bfloat16), device = "cuda"
            output_frames: T_out (12 for T_in = 7)
        returns:
            latents: [B, 24, T_out, 2h, 2w], same dtype as the input
        """

    @abstractmethod
    def single_forward(self, latents: torch.Tensor, output_frames: int) -> torch.Tensor:
        """
        Runs the underlying model exactly once on dummy internal inputs (e.g. random noise and a fixed noise level).
        Used only by the latency and memory benchmark.
        args:
            latents: [B, 24, T_in, h, w]
            output_frames: T_out
        returns:
            tensor: model output for the [T_out, 2h, 2w] grid, any dtype
        """

    @abstractmethod
    def get_name(self) -> str:
        """
        Returns the name of the upscaler, equal to its file name without extension.
        """
