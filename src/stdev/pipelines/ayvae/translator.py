"""Same-resolution FLUX.2 RGB and Qwen / Ming RGBA to Ay flow and guided RF transfer."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from stdev.paths import PAIR_CACHE_DIRECTORY
from stdev.pipelines.ayvae.rgb_source import SOURCES
from stdev.pipelines.flux2.distill.student import GuidedConditioningEncoder
from stdev.pipelines.flux2.model import FluxUpscalerTransformer, ModelConfig, shift_sigmas
from stdev.training.run_paths import training_run_paths

MING_ROOT = PAIR_CACHE_DIRECTORY / "ayvae_ming_v1"
QWEN_ROOT = PAIR_CACHE_DIRECTORY / "ayvae_qwen_v1"
ROOT = PAIR_CACHE_DIRECTORY / "ayvae_flux_v1"
PARENTS = {
    "flow": "ayvae_pretrain_v1",
    "rf": "ayvae_rf_v1",
    "100": "ayvae_dmd_100_double_v1",
    "20": "ayvae_dmd_20_double_v1",
}


def run(kind: str) -> Path:
    key = kind.split("_")[0]
    if key in SOURCES:
        return training_run_paths(f"ayvae_{key}_v1" + kind[len(key) :]).root
    if kind.startswith("ming"):
        return training_run_paths("ayvae_ming_v1" + kind[4:]).root
    if kind.startswith("qwen"):
        return training_run_paths("ayvae_qwen_v1" + kind[4:]).root
    return training_run_paths("ayvae_flux_v1_" + kind).root


def parent() -> dict:
    return torch.load(
        training_run_paths(PARENTS["flow"]).checkpoints / "checkpoint_000165351.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )


def pairs(extra: bool = False) -> list[np.ndarray]:
    names = ["pairs", "extra"] if extra else ["pairs"]
    return [np.load(ROOT / f"{name}{i}.npy", mmap_mode="r") for name in names for i in range(8)]


def batch(data: list[np.ndarray], ids: list[int]) -> torch.Tensor:
    """Return FP32 [B,64,128,128] source and target codes."""
    return torch.tensor(
        np.stack(
            [data[i % 8][i // 8] if i < 8320 else data[8 + i % 8][(i - 8320) // 8] for i in ids]
        ),
        device="cuda",
    ).float()


@torch.no_grad()
def fit() -> None:
    data = pairs()
    stats = {
        k: v.flatten()[:32].reshape(1, 32, 1, 1).cuda().float()
        for k, v in parent()["statistics"].items()
        if k in ("center", "scale")
    }
    gram = torch.zeros(321, 321, device="cuda", dtype=torch.float64)
    for i in range(128, 640, 8):
        x, y = batch(data, list(range(i, i + 8))).chunk(2, 1)
        patches = functional.unfold(x, 3, padding=1, stride=3)
        target = ((y - stats["center"]) / stats["scale"])[:, :, ::3, ::3].flatten(2)
        samples = (
            torch.cat([patches, torch.ones_like(patches[:, :1]), target], 1)
            .transpose(1, 2)
            .reshape(-1, 321)
        )
        gram.add_(samples.T @ samples)
    gram /= gram[288, 288].item()
    matrix = torch.linalg.solve(
        gram[:289, :289] + 1e-5 * torch.eye(289, device="cuda"), gram[:289, 289:]
    )
    stats.update(
        kernel=matrix[:-1].T.reshape(32, 32, 3, 3).contiguous().float(),
        bias=matrix[-1].float(),
        std=(gram[289:, 289:] - gram[289:, :289] @ matrix).diag().sqrt().float().view(1, 32, 1, 1),
    )
    print("ridge residual", stats["std"].flatten().tolist())
    save_file(stats, ROOT / "ridge.safetensors")


def align(x: torch.Tensor, stats: dict) -> torch.Tensor:
    """Map normalized FLUX [B,32,H,W] or packed RGB(A) [B,Cin,H/2,W/2] to standardized Ay [B,32 or 48,H,W]."""
    base = functional.conv2d(x, stats["kernel"], stats["bias"], padding=1)
    return functional.pixel_shuffle(base, 2) if base.shape[1] in (128, 192) else base


class Translator(FluxUpscalerTransformer):
    def __init__(self, config: ModelConfig, guided: bool, packed_width: int | None = None) -> None:
        super().__init__(config)
        self.guided = guided
        self.packed = packed_width is not None
        self.rgba = len(config.residual_std) == 48
        if self.rgba:
            self.input_conv = torch.nn.Conv2d(96, config.width, 3, padding=1)
            self.output = torch.nn.Linear(config.width, 48)
        self.source_encoder.input_conv = torch.nn.Conv2d(
            packed_width or (64 if self.rgba else 128), config.source_encoder_width, 3, padding=1
        )
        if guided:
            self.conditioning = GuidedConditioningEncoder(config.condition_dim)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        source: torch.Tensor,
        base: torch.Tensor,
        hff: torch.Tensor,
        mask: torch.Tensor,
        guidance: torch.Tensor,
    ) -> torch.Tensor:
        """Residual and ridge [B,C,H,W] with C=32 for FLUX [B,32,H,W] or 48 for packed RGB(A) [B,Cin,H/2,W/2], sigma/HFF [0,1], bool availability and CFG [1,2] each [B]. Return velocity shaped like x."""
        condition = (
            self.conditioning(t, hff, mask, guidance)
            if self.guided
            else self.conditioning(t, hff, mask)
        )
        features = self.input_conv(torch.cat([x, base], 1)) + self.source_encoder(
            source if self.rgba or self.packed else functional.pixel_unshuffle(source, 2)
        )
        tokens = features.permute(0, 2, 3, 1)
        for index, block in enumerate(self.blocks):
            if self.training and index < self.checkpointed_blocks:
                tokens = torch.utils.checkpoint.checkpoint(
                    block, tokens, condition, use_reentrant=False
                )
            else:
                tokens = block(tokens, condition)
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, -1)
        return (
            self.output(self.output_norm(tokens) * (1 + scale) + shift).permute(0, 3, 1, 2).float()
        )


def initialize(kind: str, stats: dict) -> Translator:
    if kind in SOURCES:
        model = initialize("compactwarm", stats)
        model.packed = True
        model.source_encoder.input_conv = torch.nn.Conv2d(
            SOURCES[kind][-1], model.config.source_encoder_width, 3, padding=1
        ).cuda()
        return model
    if kind == "compactrandom":
        from stdev.pipelines.ayvae.compact import student_config

        return Translator(student_config(100, tuple(stats["std"].flatten().tolist())), False).cuda()
    if kind == "flow":
        checkpoint = parent()
        config = checkpoint["model_config"]
        state = checkpoint["model"]
    else:
        with safe_open(
            training_run_paths(
                "ayvae_s100m_v1" if kind in ("compactwarm", "qwen", "ming") else PARENTS[kind]
            ).snapshots
            / "final.safetensors",
            framework="pt",
        ) as f:
            config = json.loads(f.metadata()["steppe"])["model_config"]
            prefix = "raw." if kind in ("compactwarm", "qwen", "ming") else "ema."
            state = {k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        if kind in ("compactwarm", "qwen", "ming"):
            from stdev.pipelines.flux2.model import sinusoidal_embedding

            projection = GuidedConditioningEncoder(config["condition_dim"]).guidance_projection
            prefix = "conditioning.guidance_projection."
            projection.load_state_dict(
                {k.removeprefix(prefix): state.pop(k) for k in list(state) if k.startswith(prefix)}
            )
            bias = "conditioning.sigma_projection.2.bias"
            state[bias] = (
                state[bias].float()
                + projection(sinusoidal_embedding(torch.zeros(1), 500.0))[0].detach()
            )
    config["residual_std"] = tuple(stats["std"].flatten().tolist())
    model = Translator(ModelConfig(**config), kind not in ("flow", "compactwarm", "qwen", "ming"))
    if kind in ("qwen", "ming"):
        for suffix in ("weight", "bias"):
            key = "source_encoder.input_conv." + suffix
            state[key] = model.state_dict()[key]
        model.load_state_dict(state)
        return model.cuda()
    weights = state["input_conv.weight"]
    state["input_conv.weight"] = torch.cat([weights[:, :32], weights[:, 48:80]], 1)
    state["source_encoder.input_conv.weight"] = (
        state["source_encoder.input_conv.weight"][:, :32].repeat_interleave(4, 1) / 4
    )
    for suffix in ["weight", "bias"]:
        state["output." + suffix] = state["output." + suffix][:32]
    model.load_state_dict(state)
    return model.cuda()


def restore(path: Path) -> tuple[Translator, dict]:
    with safe_open(path, framework="pt") as f:
        info = json.loads(f.metadata()["translator"])
    state = load_file(path)
    kernel = state["stats.kernel"]
    width = kernel.shape[1] if kernel.shape[0] == 128 else None
    model = Translator(ModelConfig(**info["config"]), info["kind"] != "flow", width)
    stats = {k[6:]: state.pop(k).cuda() for k in list(state) if k.startswith("stats.")}
    model.load_state_dict(state)
    return model.cuda().eval(), stats


@torch.no_grad()
def sample(
    model: Translator,
    source: torch.Tensor,
    base: torch.Tensor,
    noise: torch.Tensor,
    hff: torch.Tensor,
    mask: torch.Tensor,
    guidance: torch.Tensor,
    calls: int = 4,
) -> torch.Tensor:
    """FLUX [B,32,H,W] or packed RGB(A) [B,Cin,H/2,W/2], ridge and noise [B,32 or 48,H,W], HFF [0,1], bool mask and CFG [1,2] each [B]. Return standardized residual like noise."""
    residual = noise
    cfg = not model.guided and bool((guidance != 1).any())
    times = shift_sigmas(
        torch.linspace(1, 0, 2 if model.guided else calls + 1, device="cuda"), 1.25
    )
    previous = last = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for time, delta in zip(times[:-1], times.diff(), strict=True):
            args = (residual, time.expand(len(source)), source, base)
            velocity = model(*args, hff, mask, guidance)
            if cfg:
                negative = model(*args, hff, torch.zeros_like(mask), guidance)
                velocity = negative + guidance[:, None, None, None] * (velocity - negative)
            update = (
                velocity
                if previous is None
                else velocity + 0.55 * (delta / last) * (velocity - previous)
            )
            residual = residual + delta * update
            previous, last = velocity, delta
    return residual
