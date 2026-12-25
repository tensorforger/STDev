"""Original Steppe models with an explicit gradient boundary for each stage."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional

from stdev.paths import RESEARCH_OUTPUTS_DIRECTORY, TRAINING_RUNS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import TEACHER, TEACHER_HASH
from stdev.pipelines.ayvae.rf import GuidedAyUpscaler
from stdev.pipelines.ayvae.translator import Translator, align, restore, run
from stdev.pipelines.flux2.model import ModelConfig, shift_sigmas
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

UPSCALERS = {500: "ayvae_rf_v1", 100: "ayvae_dmd_100_double_v1", 20: "ayvae_dmd_20_double_v1"}
ROOT = RESEARCH_OUTPUTS_DIRECTORY / "ar13_recursive"


def initial_translator(source: str, calls: int) -> Path:
    if calls not in (1, 4):
        raise ValueError(calls)
    key = "production" if source == "flux2" else source
    return run(key + ("_rf4" if calls == 1 else "")) / "final.safetensors"


def initial_upscaler(size: int) -> Path:
    return TRAINING_RUNS_DIRECTORY / UPSCALERS[size] / "final.safetensors"


def checkpoint(number: int, part: str, weights: str = "ema") -> Path:
    return ROOT / f"run_{number:04d}" / "checkpoints" / f"{part}_{weights}.safetensors"


def network(model: nn.Module, trainable: bool) -> nn.Module:
    dtype = torch.float32 if trainable else torch.bfloat16
    model.to(device="cuda", dtype=dtype, memory_format=torch.channels_last)
    model.requires_grad_(trainable).train(trainable)
    model.conditioning.hff_projection.requires_grad_(False)
    return model


def metadata(path: Path) -> dict:
    with safe_open(path, framework="pt") as handle:
        return handle.metadata()


def export(
    path: Path, parent: Path, net: nn.Module, stats: dict[str, Tensor], record: dict
) -> None:
    """Write BF16 model weights and unchanged FP32 calibration tensors in the parent format."""
    info = metadata(parent)
    prefix = "ema." if "steppe" in info else ""
    state = {
        prefix + k: v.detach().bfloat16().cpu().contiguous() for k, v in net.state_dict().items()
    }
    state.update({"stats." + k: v.detach().cpu().contiguous() for k, v in stats.items()})
    info["ar13"] = json.dumps(record)
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix(".pending")
    save_file(state, pending, metadata=info)
    pending.replace(path)


class Translation(nn.Module):
    """Reproduce the one-step student or corrected four-call base with last-call gradients."""

    def __init__(self, path: Path, trainable: bool = False) -> None:
        super().__init__()
        self.path = path
        model, self.stats = restore(path)
        self.model: Translator = network(model, trainable)
        self.calls = json.loads(metadata(path)["translator"]).get("calls", 4)
        self.rgba = model.rgba

    def forward(self, codes: Tensor, noise: Tensor, gradients: int = 1) -> Tensor:
        """Normalized [B,C,h,w] and Gaussian [B,32 or 48,H,W] to raw Ay codes shaped like noise."""
        with torch.autocast("cuda", enabled=False):
            base = align(codes.float(), self.stats)
        if base.shape != noise.shape:
            raise ValueError((base.shape, noise.shape))
        zeros = codes.new_zeros(len(codes), dtype=torch.float32)
        times = shift_sigmas(torch.linspace(1, 0, self.calls + 1, device=codes.device), 1.25)
        residual = noise.float()
        previous = None
        last = 1.0
        for index, (time, delta) in enumerate(zip(times[:-1], times.diff(), strict=True)):
            with torch.set_grad_enabled(
                torch.is_grad_enabled() and index >= self.calls - gradients
            ):
                velocity = self.model(
                    residual, time.expand(len(codes)), codes, base, zeros, zeros.bool(), zeros + 1
                )
                estimate = (
                    velocity
                    if previous is None
                    else velocity + 0.55 * (delta / last) * (velocity - previous)
                )
                residual = residual + delta * estimate
                previous, last = velocity, delta
        return (base + self.stats["std"] * residual) * self.stats["scale"] + self.stats["center"]


class Upscale(nn.Module):
    """One-step Steppe-AyVAE conditional residual, with gradients to either side of the source."""

    def __init__(self, path: Path, trainable: bool = False) -> None:
        super().__init__()
        self.path = path
        with safe_open(path, framework="pt") as handle:
            header = json.loads(handle.metadata()["steppe"])
            if header["teacher_sha256"] != TEACHER_HASH:
                raise ValueError("Incompatible AyVAE")
            state = {k[4:]: handle.get_tensor(k) for k in handle.keys() if k.startswith("ema.")}
            self.stats = {
                k[6:]: handle.get_tensor(k).cuda() for k in handle.keys() if k.startswith("stats.")
            }
        model = GuidedAyUpscaler(ModelConfig(**header["model_config"]))
        model.load_state_dict(state, strict=True, assign=True)
        self.model: GuidedAyUpscaler = network(model, trainable)

    def forward(
        self, raw: Tensor, noise: Tensor, hff: Tensor | None = None, guidance: float = 1.0
    ) -> Tensor:
        """Raw [B,48,h,w], Gaussian [B,48,2h,2w], optional HFF [B] to raw [B,48,2h,2w]."""
        source = (raw - self.stats["center"]) / self.stats["scale"]
        base = functional.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
        ones = source.new_ones(len(raw))
        mask = torch.full_like(ones, hff is not None, dtype=torch.bool)
        with torch.autocast(
            "cuda", torch.bfloat16, enabled=self.model.training, cache_enabled=False
        ):
            velocity = self.model(
                noise.bfloat16(),
                ones,
                source.bfloat16(),
                ones * 0 if hff is None else hff,
                mask,
                guidance * ones,
            ).float()
        return (
            base * self.stats["scale"]
            + self.stats["center"]
            + (noise - velocity) * self.stats["residual"]
        )


class FrozenAy(nn.Module):
    """Keep the entire production teacher fixed, including the separate opacity codec."""

    def __init__(self) -> None:
        super().__init__()
        self.pair = SteppeRGBAVAE(TEACHER).model.eval().requires_grad_(False)
        self.opaque: dict[tuple[int, int], Tensor] = {}

    @torch.no_grad()
    def alpha(self, height: int, width: int) -> Tensor:
        """Raw encoded constant opacity [1,16,h,w] with the true spatial boundary."""
        if (height, width) not in self.opaque:
            image = torch.ones(1, 1, height * 8, width * 8, device="cuda")
            with torch.autocast("cuda", enabled=False):
                self.opaque[height, width] = self.pair.alpha.encode(image)[:, :, 0]
        return self.opaque[height, width]

    def complete(self, raw: Tensor) -> Tensor:
        """Append opacity when necessary, returning raw [B,48,h,w] from [B,32 or 48,h,w]."""
        if raw.shape[1] == 48:
            return raw
        alpha = self.alpha(*raw.shape[-2:])
        return torch.cat((raw, alpha.expand(len(raw), -1, -1, -1)), 1)

    def forward(self, raw: Tensor, alpha: bool = False) -> Tensor:
        """Raw [B,32 or 48,h,w] to differentiable signed RGB(A) [B,3 or 4,8h,8w]."""
        codes = raw.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        if alpha:
            return self.pair.reconstruct(codes)
        return self.pair.rgb.reconstruct(codes[:, :32]).float()
