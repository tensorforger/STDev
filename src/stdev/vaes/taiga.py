"""Taiga native image decoders. Load a single effort without any training dependency."""

import copy
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional

from stdev.paths import EXPORTS_DIRECTORY
from stdev.pipelines.taiga.replay import CudaDecoder
from stdev.vaes.vae import VAE

FORMAT = "stdev.taiga.decoder.v1"
SOURCES = {"h3": (24, 16), "flux": (32, 8)}
EFFORTS = ("low", "medium", "high")


def decoder_name(source: str, effort: str) -> str:
    if source not in SOURCES or effort not in EFFORTS:
        raise ValueError((source, effort))
    return f"taiga_{source}_v1_{effort}_bf16.safetensors"


def read_metadata(path: Path) -> dict:
    """Read only the decoder description. Architecture selection is restricted to this package."""
    with safe_open(path, framework="pt", device="cpu") as package:
        metadata = package.metadata() or {}
    if metadata.get("format") != FORMAT:
        raise ValueError(f"Expected a {FORMAT} safetensors file")
    spec = json.loads(metadata["taiga"])
    if spec["effort"] not in EFFORTS:
        raise ValueError("Unknown latent space or effort")
    if "space" in spec:
        from stdev.pipelines.taiga.direct import LatentSpace

        space = LatentSpace(**spec["space"])
        if spec["architecture"] not in ("direct", "bridge", "transport"):
            raise ValueError("Expected a direct, one-call or flow adaptation")
        if (
            space.name != spec["source"]
            or spec.get("input") != "normalized"
            or "normalization" in spec
        ):
            raise ValueError("Portable packages require normalized native means")
        if space.name in SOURCES and SOURCES[space.name] != (space.channels, space.stride):
            raise ValueError("Incorrect registered source geometry")
    elif spec["source"] not in SOURCES:
        raise ValueError("Unknown source without an explicit space")
    return spec


def build(spec: dict) -> nn.Module:
    """Create a known inference architecture with no model code supplied by the checkpoint."""
    from stdev.pipelines.taiga.direct import Direct, LatentSpace

    source = LatentSpace(**spec["space"]) if "space" in spec else spec["source"]
    if spec["architecture"] == "direct":
        return Direct(source, **spec["network"])
    if spec["architecture"] == "bridge":
        from stdev.pipelines.taiga.bridge import Bridge

        return Bridge(source, **spec["network"])
    if spec["architecture"] == "transport":
        from stdev.pipelines.taiga.transport import Transport

        return Transport(source, **spec["network"])
    raise ValueError("Unrecognized Taiga architecture")


class TaigaDecoder(nn.Module):
    """One effort of a frozen decoder. Latents follow the native STDev encoder convention.

    High and Medium restrict attention and convolutions to the actual image domain.
    Set mask_partial=False only to reproduce the first nonaligned diagnostic runs.
    Low and dimensions divisible by 64 in both axes are unchanged.
    """

    def __init__(
        self,
        path: str | Path,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        mask_partial: bool = True,
    ) -> None:
        super().__init__()
        self.metadata = read_metadata(Path(path))
        self.source = self.metadata["source"]
        self.effort = self.metadata["effort"]
        geometry = self.metadata.get("space")
        if geometry:
            self.channels, self.stride = geometry["channels"], geometry["stride"]
        else:
            self.channels, self.stride = SOURCES[self.source]
        self.model = build(self.metadata)
        if self.metadata["architecture"] in ("bridge", "transport"):
            self.model.mask_partial = mask_partial
        self._accelerated = False
        weights = load_file(path, device="cpu")
        self.model.load_state_dict(weights, strict=True, assign=True)
        self.model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
        size = 24 if self.source == "h3" else 128
        for name in ("mean", "std"):
            if geometry:
                self.register_buffer(name, torch.empty(0, device=device), persistent=False)
                continue
            values = torch.tensor(self.metadata["normalization"][name], dtype=torch.float32)
            if (
                values.shape != (size,)
                or not values.isfinite().all()
                or (name == "std" and (values <= 0).any())
            ):
                raise ValueError(f"Invalid {name} values")
            self.register_buffer(name, values.reshape(1, size, 1, 1).to(device), persistent=False)
        self.requires_grad_(False).eval()

    @classmethod
    def from_effort(
        cls,
        source: str,
        effort: str,
        *,
        folder: Path = EXPORTS_DIRECTORY,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        mask_partial: bool = True,
    ) -> "TaigaDecoder":
        """Load only the requested effort, checking the encoder and tag against the file contents."""
        decoder = cls(
            folder / decoder_name(source, effort), device, dtype, mask_partial=mask_partial
        )
        if decoder.source != source or decoder.effort != effort:
            raise ValueError("Decoder metadata and filename disagree")
        return decoder

    @property
    def device(self) -> torch.device:
        return self.mean.device

    def inputs(self, latents: Tensor, *, on_cpu: bool = False) -> Tensor:
        """Clean [B,C,h,w] or [B,C,1,h,w] floating codes to dense-image coordinates [B,C,h,w]."""
        if latents.ndim == 5 and latents.shape[2] == 1:
            latents = latents[:, :, 0]
        if (
            latents.ndim != 4
            or latents.shape[1] != self.channels
            or not latents.is_floating_point()
            or min(latents.shape) <= 0
        ):
            raise ValueError(
                f"Expected floating {self.source} means with {self.channels} channels and a single frame"
            )
        if self.stride == 8 and any(length % 2 for length in latents.shape[-2:]):
            raise ValueError("Stride-eight inputs require even latent height and width")
        return latents.to(device="cpu" if on_cpu else self.device)

    def unpack(
        self,
        packed: Tensor,
        image_size: tuple[int, int] | None = None,
        *,
        on_cpu: bool = False,
    ) -> Tensor:
        """Unpack normalized image-only tokens in raster order, without applying normalization.

        Args:
            packed: floating [B,N,D] or [B,D,H/16,W/16], N=(H/16)*(W/16).
                D is 24 for H3 and 128 for FLUX.2 in (channel, dy, dx) order.
            image_size: (H,W) in RGB pixels, required for a sequence.
            on_cpu: keep the result on CPU for host-state tiled decoding.
        Returns:
            FP32 spatial means [B,C,H/s,W/s] for the decoder's native stride s.
        """
        scale = 16 // self.stride
        channels = self.channels * scale**2
        if packed.ndim not in (3, 4) or min(packed.shape) < 1 or not packed.is_floating_point():
            raise ValueError("Expected a floating image token sequence or a packed image grid")
        if image_size is None:
            if packed.ndim != 4:
                raise ValueError("Supply the image height and width for raster tokens")
            image_size = (packed.shape[2] * 16, packed.shape[3] * 16)
        if len(image_size) != 2 or any(
            not isinstance(n, int) or n < 16 or n % 16 for n in image_size
        ):
            raise ValueError("Use positive pixel dimensions divisible by 16")
        height, width = image_size[0] // 16, image_size[1] // 16
        if packed.ndim == 3:
            if packed.shape[1:] != (height * width, channels):
                raise ValueError(f"Expected {height * width} image tokens of width {channels}")
            packed = packed.transpose(1, 2).unflatten(2, (height, width))
        elif packed.shape[1:] != (channels, height, width):
            raise ValueError(f"Expected a [B,{channels},{height},{width}] packed grid")
        grid = packed.to(device="cpu" if on_cpu else self.device, dtype=torch.float32)
        return (functional.pixel_shuffle(grid, scale) if scale > 1 else grid).contiguous()

    def normalize(self, raw: Tensor, *, on_cpu: bool = False) -> Tensor:
        """Convert raw Diffusers posterior modes [B,C,h,w] or [B,C,1,h,w] to normalized FP32 NCHW."""
        if "space" in self.metadata:
            raise ValueError("Apply the training encoder's normalization before calling decode")
        values = self.inputs(raw, on_cpu=on_cpu).float()
        mean, std = self.mean.to(values.device), self.std.to(values.device)
        if self.source == "flux":
            packed = functional.pixel_unshuffle(values, 2)
            return functional.pixel_shuffle((packed - mean) / std, 2)
        return (values - mean) / std

    @torch.inference_mode()
    def decode(
        self,
        latents: Tensor,
        *,
        core: int = 0,
        destination: torch.device | str | None = None,
        seed: int | None = None,
        noise: Tensor | None = None,
        offload_tokens: bool = False,
        offload_state: bool = False,
        pin_tokens: bool = False,
        token_group: int = 4,
    ) -> Tensor:
        """Decode a full frame, optionally rendering nonoverlapping output cores.

        args:
            latents: normalized [B,C,H/s,W/s] means, native channels C and stride s,
                with optional singleton time after channels, H and W multiples of 16
            core: tile center size in output pixels, multiple of 64, zero for full rendering
            destination: device of returned RGB. Use 'cpu' for host assembly
            seed: optional local seed for internal texture noise
            noise: optional pre-scaled FP32 [B,32,H/8,W/8] field, shared across tiles
            offload_tokens: store wide intermediate maps of a tiled stochastic decoder on CPU
            offload_state: keep inputs, full-frame maps and any solver state on CPU.
                Implies token offload for flows. Seeded noise is drawn on the CPU in this mode.
                Pass the same explicit field on each device for matched draws.
            pin_tokens: use pinned RAM for asynchronous token copies on CUDA
            token_group: number of transformer blocks between token transfers
        returns:
            pixels: unclamped FP32 RGB [B,3,H,W] on the unit scale
        """
        direct = self.metadata["architecture"] == "direct"
        if not direct and offload_state:
            offload_tokens = True
        if (offload_tokens or offload_state) and not core:
            raise ValueError("Use a positive tile core with host offload")
        if token_group < 1 or (not offload_tokens and (token_group != 4 or pin_tokens)):
            raise ValueError("Choose a positive block count and enable host offload")
        if pin_tokens and self.device.type != "cuda":
            raise ValueError("Pinned token transfers require a CUDA decoder")
        codes = self.inputs(latents, on_cpu=offload_state)
        if core < 0 or core % 64:
            raise ValueError("Core size must be zero or a positive multiple of 64 pixels")
        if seed is not None and noise is not None:
            raise ValueError("Specify either noise or a seed")
        with torch.cuda.device_of(self.mean):
            if direct:
                if offload_tokens:
                    raise ValueError("Direct decoding has no transformer workspaces to offload")
                if noise is not None:
                    raise ValueError("A direct decoder takes no noise field")
                if offload_state and destination is None:
                    destination = self.device
                return self.model.decode(codes, core, destination, host_state=offload_state)
            factor = self.stride // 8
            shape = (len(codes), 32, codes.shape[2] * factor, codes.shape[3] * factor)
            if seed is not None:
                generator = torch.Generator(device=codes.device).manual_seed(seed)
                noise = (
                    torch.randn(
                        shape, generator=generator, device=codes.device, dtype=torch.float32
                    )
                    * self.model.noise
                )
            if noise is not None and (
                noise.device != codes.device or noise.dtype != torch.float32 or noise.shape != shape
            ):
                raise ValueError(f"Expected FP32 noise of shape {shape} on {codes.device}")
            if offload_tokens:
                from stdev.pipelines.taiga.streamed import decode_streamed

                return decode_streamed(
                    self.model,
                    codes,
                    core,
                    destination,
                    noise,
                    group=token_group,
                    pinned=pin_tokens,
                    host_state=offload_state,
                )
            return self.model.decode(codes, core, destination, noise=noise)

    @torch.inference_mode()
    def accelerated(self) -> "TaigaDecoder":
        """Specialize a frozen BF16 CUDA decoder for inference at variable shapes.

        The returned decoder shares unchanged tensors with the original. Keep both
        on the current device with the same weights for the rest of their lifetime.
        """
        if self._accelerated:
            return self
        from stdev.pipelines.taiga.accelerated import accelerated_model

        model = accelerated_model(self.model)
        result = copy.deepcopy(self, {id(self.model): model})
        result._accelerated = True
        return result

    @torch.inference_mode()
    def float8(self, calibration: Tensor, *, seed: int = 14303) -> "TaigaDecoder":
        """Specialize just the flow predictor projections for E4M3 inference on CUDA.

        args:
            calibration: normalized [N,C,H/s,W/s] means of representative training images
            seed: local seed for texture noise during calibration
        returns:
            decoder: frozen inference copy with BF16 convolutions and FP8 dense projections.
                Keep this copy on its original GPU. It retains no calibration images.
        """
        if self.metadata["architecture"] == "direct":
            raise ValueError("Float8 requires a flow predictor")
        if self.device.type != "cuda":
            raise ValueError("Use a CUDA decoder for Float8 inference")
        from stdev.pipelines.taiga.float8 import calibrate, specialize

        with torch.cuda.device(self.device):
            accelerated = self.accelerated()
            scales = calibrate(accelerated.model, self.inputs(calibration), seed=seed)
            model = specialize(accelerated.model, "all", scales)
            result = copy.deepcopy(accelerated, {id(accelerated.model): model})
            result.projection_scales = scales
        return result

    def capture(
        self,
        example: Tensor,
        *,
        fuse_preview: bool = False,
        optimized: bool = False,
        fused_context: bool = False,
        fused_rgb: bool = False,
    ) -> CudaDecoder:
        """Create a repeated-call graph for normalized FP32 CUDA [B,C,h,w] means.

        The optimized BF16 kernels can change roundoff and the sampled RGB.
        Set fused_context with optimized on a Low preview to compute its global
        descriptor during packing. This supports at most 65,536 stride-16 sites.
        Add fused_rgb to write RGB during the final convolution of a Low preview.
        Use the same precision, device and weights throughout the lifetime of a graph.
        """
        if example.device != self.device:
            raise ValueError("Capture on the device holding the decoder")
        if self._accelerated and fuse_preview:
            raise ValueError("The preview layers have already been specialized")
        if fused_rgb and not fused_context:
            raise ValueError("Use fused context with the single-pass RGB projection")
        if fused_context:
            if self._accelerated:
                from stdev.pipelines.taiga.fused_context import ContextPreview

                self.inputs(example)
                return ContextPreview(self.model, fused_rgb=fused_rgb).capture(example)
            if not optimized:
                raise ValueError("Enable optimized capture for fused context")
        if optimized and not self._accelerated:
            from stdev.pipelines.taiga.accelerated import capture_optimized

            if fuse_preview:
                raise ValueError("Choose optimized inference or the subpixel-only preview path")
            self.inputs(example)
            return capture_optimized(
                self.model, example, fused_context=fused_context, fused_rgb=fused_rgb
            )
        if fuse_preview:
            from stdev.pipelines.taiga.preview import FastPreview

            self.inputs(example)
            with torch.cuda.device(self.device):
                return CudaDecoder(FastPreview(self.model), example)
        return CudaDecoder(
            self.decode,
            example,
            noise_scale=getattr(self.model, "noise", None),
            native_stride=self.stride,
        )

    def forward(self, latents: Tensor) -> Tensor:
        """[B,C,h,w] or [B,C,1,h,w] normalized means to [B,3,H,W] unclamped FP32 unit RGB."""
        return self.decode(latents)


class TaigaVAE(VAE):
    """Optional native encoder with a Taiga decoder using the common image VAE interface."""

    NAME = "taiga"

    def __init__(
        self,
        path: str | Path,
        native_path: str | Path,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        decoder = TaigaDecoder(path, device=device, dtype=dtype)
        if "space" in decoder.metadata:
            raise ValueError("Use TaigaDecoder and the original encoder for portable adaptations")
        super().__init__(3, decoder.channels, decoder.stride, 1, False, size_multiple=16)
        self.decoder = decoder
        if decoder.source == "h3":
            from stdev.vaes.minimax_h3_image_vae import MiniMaxH3ImageVAE

            native = MiniMaxH3ImageVAE(str(native_path), device=device, dtype=torch.bfloat16)
        else:
            from stdev.vaes.flux_2_vae import Flux2VAE

            native = Flux2VAE(str(native_path), device=device, dtype=torch.bfloat16)
        del native.model.decoder
        self.native = native
        torch.testing.assert_close(
            native.mean.flatten(), decoder.mean.flatten(), atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            native.std.flatten(), decoder.std.flatten(), atol=1e-6, rtol=1e-6
        )
        self.requires_grad_(False).eval()

    def _encode(self, pixels: Tensor) -> Tensor:
        """[B,3,1,H,W] unit RGB to [B,C,1,h,w] normalized FP32 posterior means."""
        return self.native.encode(pixels[:, :, 0])

    def _decode(self, latents: Tensor) -> Tensor:
        """[B,C,1,h,w] normalized FP32 posterior means to [B,3,1,H,W] unclamped unit RGB."""
        return self.decoder.decode(latents).unsqueeze(2)
