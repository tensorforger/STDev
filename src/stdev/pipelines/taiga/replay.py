"""Capture a fixed-size Taiga inference graph and safely reuse its storage."""

from collections.abc import Callable
from threading import Lock

import torch
from torch import Tensor


class CudaDecoder:
    """A fixed-shape inference callable. Each call owns its returned RGB tensor.

    Keep the decoder weights on the same device and unchanged for the lifetime of
    the graph. Construct a new graph after a weight, device or precision change.
    Capture is intended for single-process inference outside any other capture.
    """

    @torch.inference_mode()
    def __init__(
        self,
        decode: Callable[..., Tensor],
        example: Tensor,
        *,
        noise_scale: float | None = None,
        native_stride: int | None = None,
        final_projection: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        """Capture normalized FP32 CUDA means [B,C,h,w] to RGB [B,3,H,W] in nominal unit range.

        A stochastic decoder takes an explicit noise keyword. Allocate it once, then refresh
        its contents before each graph invocation. A user-provided field is already scaled.
        Supply native_stride for a custom latent layout. Only H3 and FLUX.2 have defaults.
        An optional final projection maps a captured feature tensor to a fresh RGB
        allocation on every call. It runs on the replay stream under the same lock.
        """
        if not example.is_cuda or example.dtype != torch.float32 or example.ndim != 4:
            raise ValueError("The example must contain normalized FP32 CUDA means [B,C,h,w]")
        if not all(example.shape):
            raise ValueError("Empty input")
        self.device = example.device
        self.shape = example.shape
        self.decode = decode
        self.final_projection = final_projection
        self.noise_scale = noise_scale
        self.noise: Tensor | None = None
        self.lock = Lock()
        with torch.cuda.device(self.device):
            initial = torch.cuda.memory_allocated(self.device)
            current = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.inputs = torch.empty_like(example, memory_format=torch.contiguous_format)
                self.inputs.copy_(example)
                if noise_scale is not None:
                    if native_stride is None:
                        native_stride = {24: 16, 32: 8}.get(example.shape[1])
                    if noise_scale < 0 or native_stride not in (8, 16):
                        raise ValueError("Invalid native input or noise scale")
                    factor = native_stride // 8
                    shape = (len(example), 32, example.shape[2] * factor, example.shape[3] * factor)
                    generator = torch.Generator(device=self.device).manual_seed(917)
                    self.noise = torch.randn(
                        shape, device=self.device, dtype=torch.float32, generator=generator
                    )
                    self.noise.mul_(noise_scale)
                for _ in range(4):
                    features = self.render()
                    rgb = features if final_projection is None else final_projection(features)
                del features
                if (
                    rgb.ndim != 4
                    or rgb.shape[:2] != (example.shape[0], 3)
                    or rgb.dtype != torch.float32
                    or rgb.device != self.device
                    or not rgb.isfinite().all()
                ):
                    raise ValueError("Expected finite FP32 CUDA RGB [B,3,H,W]")
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.outputs = self.render()
                self.graph.replay()
                candidate = (
                    self.outputs if final_projection is None else final_projection(self.outputs)
                )
                if final_projection is not None:
                    pointer = candidate.untyped_storage().data_ptr()
                    if pointer in (
                        self.outputs.untyped_storage().data_ptr(),
                        rgb.untyped_storage().data_ptr(),
                    ):
                        raise ValueError("The final projection must allocate a fresh output")
                torch.testing.assert_close(candidate, rgb, rtol=0.0001, atol=1e-5)
                del candidate, rgb
                self.finished = torch.cuda.Event()
                self.finished.record(stream)
            current.wait_stream(stream)
            self.resident_bytes = torch.cuda.memory_allocated(self.device) - initial
            snapshot = torch.cuda.memory_snapshot(self.graph.pool(), include_traces=False)
            self.pool_bytes = sum(segment["total_size"] for segment in snapshot)

    def render(self) -> Tensor:
        """Evaluate the captured prefix to [B,D,h,w] features or FP32 [B,3,H,W] RGB."""
        if self.noise is None:
            return self.decode(self.inputs)
        return self.decode(self.inputs, noise=self.noise)

    @torch.inference_mode()
    def __call__(
        self, codes: Tensor, *, seed: int | None = None, noise: Tensor | None = None
    ) -> Tensor:
        """Normalized FP32 CUDA [B,C,h,w] to FP32 CUDA RGB [B,3,H,W], unclamped.

        A fixed seed or pre-scaled FP32 CUDA field [B,32,H/8,W/8] gives a repeatable draw.
        """
        if codes.device != self.device or codes.shape != self.shape or codes.dtype != torch.float32:
            raise ValueError(f"Expected FP32 {self.device} means of shape {tuple(self.shape)}")
        if seed is not None and noise is not None:
            raise ValueError("Specify either noise or a seed")
        if noise is not None and (
            self.noise is None
            or noise.device != self.device
            or noise.shape != self.noise.shape
            or noise.dtype != torch.float32
        ):
            raise ValueError("Invalid noise field")
        with self.lock, torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self.finished)
            self.inputs.copy_(codes)
            if self.noise is not None:
                if noise is None:
                    generator = (
                        None
                        if seed is None
                        else torch.Generator(device=self.device).manual_seed(seed)
                    )
                    self.noise.normal_(generator=generator).mul_(self.noise_scale)
                else:
                    self.noise.copy_(noise)
            self.graph.replay()
            try:
                if self.final_projection is None:
                    return self.outputs.clone()
                return self.final_projection(self.outputs)
            finally:
                self.finished.record(stream)
