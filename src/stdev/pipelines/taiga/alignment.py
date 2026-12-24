"""Fit a transferable 3×3 native-to-Ay initialization from clean paired training means."""

import torch
from torch import Tensor
from torch.nn import functional


class LinearAlignment:
    """Streaming least squares without retaining any hidden states from the encoders."""

    def __init__(self, inputs: int, factor: int, device: torch.device | str) -> None:
        if inputs <= 0 or factor not in (1, 2):
            raise ValueError((inputs, factor))
        self.inputs = inputs
        self.factor = factor
        self.dimension = inputs * 9 + 1
        width = self.dimension + 32 * factor**2
        self.products = torch.zeros((width, width), device=device, dtype=torch.float64)

    @torch.no_grad()
    def add(self, native: Tensor, raw: Tensor, stride: int = 3) -> None:
        """Accumulate paired training samples at a deterministic spatial subsampling interval.

        args:
            native: [B,C,h,w] frozen, normalized native posterior means
            raw: [B,32,h*factor,w*factor] unnormalized Ay RGB posterior means of the same pictures
            stride: positive integer sample interval on the native mean grid
        """
        batch, channels, height, width = native.shape
        if channels != self.inputs or raw.shape != (
            batch,
            32,
            height * self.factor,
            width * self.factor,
        ):
            raise ValueError((native.shape, raw.shape))
        if stride <= 0:
            raise ValueError(stride)
        windows = functional.unfold(native.float(), 3, padding=1, stride=stride)
        target = functional.pixel_unshuffle(raw.float(), self.factor)[
            :, :, ::stride, ::stride
        ].flatten(2)
        values = torch.cat((windows, torch.ones_like(windows[:, :1]), target), dim=1)
        flat = values.transpose(1, 2).reshape(-1, len(self.products)).double()
        self.products.addmm_(flat.T, flat)

    @torch.no_grad()
    def solve(self, regularization: float = 1e-5) -> dict[str, Tensor]:
        """Standardize each target channel, accounting for every subpixel phase.

        returns:
            kernel: [32*factor²,C,3,3] FP32 native input weights
            bias: [32*factor²] FP32 standardized output offset
            center, scale: [1,32,1,1] FP32 mean and standard deviation in raw Ay coordinates
            std: [1,32,1,1] FP32 RMS regression residual in standardized units
        """
        size = self.dimension
        count = self.products[size - 1, size - 1]
        if count < size or not torch.isfinite(self.products).all() or regularization < 0:
            raise ValueError("Invalid or insufficient training samples")
        normalized = self.products / count
        cross = normalized[:size, size:]
        cov = normalized[:size, :size]
        target_energy = normalized.diag()[size:]
        center = cross[-1].view(32, -1).mean(1)
        scale = (target_energy.view(32, -1).mean(1) - center.square()).clamp_min(1e-12).sqrt()
        penalty = torch.eye(size, device=cov.device, dtype=cov.dtype) * regularization
        penalty[-1, -1] = 0
        solution = torch.linalg.solve(cov + penalty, cross)
        residual = (
            target_energy - 2 * (solution * cross).sum(0) + (solution * (cov @ solution)).sum(0)
        )
        sigma = residual.view(32, -1).mean(1).clamp_min(1e-12).sqrt() / scale
        divisor = scale.repeat_interleave(self.factor**2)
        kernel = (solution[:-1] / divisor).T.reshape(-1, self.inputs, 3, 3)
        bias = (solution[-1] - center.repeat_interleave(self.factor**2)) / divisor
        output = dict(
            kernel=kernel,
            bias=bias,
            scale=scale.view(1, 32, 1, 1),
            center=center.view(1, 32, 1, 1),
            std=sigma.view(1, 32, 1, 1),
        )
        return {key: value.float().contiguous() for key, value in output.items()}


class ContextAlignment:
    """Fit a biased convolution from new latent codes to existing input features."""

    def __init__(
        self, inputs: int, outputs: int, device: torch.device | str = "cpu", kernel: int = 3
    ) -> None:
        if min(inputs, outputs) < 1 or kernel not in (1, 3, 5):
            raise ValueError((inputs, outputs, kernel))
        self.kernel = kernel
        self.inputs = inputs
        self.outputs = outputs
        self.dimension = inputs * kernel**2 + 1
        self.products = torch.zeros(
            (self.dimension, self.dimension + outputs), device=device, dtype=torch.float64
        )

    @staticmethod
    def samples(codes: Tensor, weight: Tensor, bias: Tensor, stride: int = 3) -> Tensor:
        """Project packed [B,C,h,w] means with [D,C,3,3] weights and [D] bias into [N,D] samples."""
        if weight.shape[1:] != (codes.shape[1], 3, 3) or bias.shape != (len(weight),):
            raise ValueError("Expected a biased 3×3 context convolution")
        patches = functional.unfold(codes.float(), 3, padding=1, stride=stride)
        return functional.linear(
            patches.transpose(1, 2).flatten(0, 1), weight.float().flatten(1), bias.float()
        )

    @torch.no_grad()
    def add(self, codes: Tensor, target: Tensor, stride: int = 3) -> None:
        """Fit from codes [B,C,h,w] and projected features [N,D] at the same sampled sites."""
        if stride < 1 or codes.ndim != 4 or codes.shape[1] != self.inputs:
            raise ValueError((codes.shape, stride))
        patches = functional.unfold(
            codes.float(), self.kernel, padding=self.kernel // 2, stride=stride
        )
        x = functional.pad(patches.transpose(1, 2).flatten(0, 1), (0, 1), value=1).double()
        if x.shape[1] != self.dimension or target.shape != (len(x), self.outputs):
            raise ValueError((x.shape, target.shape))
        self.products.addmm_(x.T, torch.cat((x, target.double()), dim=1))

    @torch.no_grad()
    def solve(self, ridge: float = 1e-5) -> tuple[Tensor, Tensor, Tensor]:
        """Return FP32 [D,C,K,K] weights, [D] bias and train-set [D] donor mean."""
        size = self.dimension
        count = self.products[-1, size - 1]
        if count < size or ridge <= 0 or not torch.isfinite(self.products).all():
            raise ValueError("Invalid or insufficient training pairs")
        matrix = self.products / count
        penalty = torch.eye(size, dtype=matrix.dtype, device=matrix.device) * ridge
        penalty[-1, -1] = 0
        solution = torch.linalg.solve(matrix[:, :size] + penalty, matrix[:, size:])
        weight = solution[:-1].T.reshape(self.outputs, self.inputs, self.kernel, self.kernel)
        return (
            weight.float().contiguous(),
            solution[-1].float().contiguous(),
            matrix[-1, size:].float().contiguous(),
        )
