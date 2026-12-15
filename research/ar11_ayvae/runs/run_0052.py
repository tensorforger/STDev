"""Prune a short one-step teacher or initialize compact paths from scratch, then refine both."""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional
from interface import Coordinates, Experiment, Pairs, Sampler, directory
from safetensors.torch import load_file, save_file
from torch.utils.tensorboard import SummaryWriter

WIDTH = 384
DEPTH = 12
SOURCE_WIDTH = 384
CONDITION_DIM = 512
SIZES = {100: (12, 384, 512, 384), 20: (10, 192, 320, 128), 5: (6, 128, 192, 64)}
SEED = 131
PARENT = "run_0028"
PARENT_WEIGHTS = "minute_05"
PRUNE = False
SCORE_PARENT = "run_0000"
DISTRIBUTION = True
BATCH_SIZE = 4
LEARNING_RATE = 0.0017
REFINEMENT_RATE = 5e-5
PAIRED_SECONDS = 1500
FAKE_RATE = 1e-4
WARMUP = 1000
ENDPOINT_EFFORTS = ()
SECONDS = 1800
LATENT_CHANNELS = 32
TRANSFORMER_HEAD_DIM = 64
QK_NORM = True
CONDITION_NORM = True
SOURCE_ENCODER_BLOCKS = 2
FREQUENCY_DIM = 256
MAX_NORM_GROUPS = 32
SIGMA_SCALE = 1000.0
WINDOW_SIZE = 8


def make_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(MAX_NORM_GROUPS, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)


def sinusoidal_embedding(values: torch.Tensor, scale: float) -> torch.Tensor:
    """
    args:
        values: [N]
    returns:
        embedding: [N, FREQUENCY_DIM], dtype: torch.float32
    """
    half_dim = FREQUENCY_DIM // 2
    frequencies = torch.exp(
        -math.log(10000.0)
        * torch.arange(half_dim, device=values.device, dtype=torch.float32)
        / half_dim
    )  # [half_dim]
    angles = values.float()[:, None] * scale * frequencies[None, :]  # [N, half_dim]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ConditioningEncoder(nn.Module):
    """
    MLP embedding of the noise level, optionally RMS normalized.
    """

    def __init__(self, condition_width: int) -> None:
        super().__init__()
        self.sigma_projection = nn.Sequential(
            nn.Linear(FREQUENCY_DIM, condition_width),
            nn.SiLU(),
            nn.Linear(condition_width, condition_width),
        )

    def forward(self, sigmas: torch.Tensor) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
        returns:
            condition: [B, condition_width]
        """
        weight_dtype = self.sigma_projection[0].weight.dtype
        condition = self.sigma_projection(
            sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype)
        )
        return (
            functional.rms_norm(condition, (condition.shape[-1],)) if CONDITION_NORM else condition
        )


class PlainResidualBlock(nn.Module):
    """
    Unconditioned residual block (source encoder). The last convolution is zero initialized.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm_first = make_group_norm(channels)
        self.conv_first = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm_second = make_group_norm(channels)
        self.conv_second = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.zeros_(self.conv_second.weight)
        nn.init.zeros_(self.conv_second.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,H,W] features to a residual update of identical shape."""
        hidden = self.conv_first(functional.silu(self.norm_first(features)))
        return features + self.conv_second(functional.silu(self.norm_second(hidden)))


class SourceEncoder(nn.Module):
    """
    Learned 2x upsampling of the source latents: residual blocks at the source resolution and pixel shuffle.
    """

    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(LATENT_CHANNELS, channels, 3, padding=1)
        self.blocks = nn.Sequential(
            *(PlainResidualBlock(channels) for _ in range(SOURCE_ENCODER_BLOCKS))
        )
        self.upsample_norm = make_group_norm(channels)
        self.upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.output = nn.Conv2d(channels, width, 1)

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, H, W]
        returns:
            features: [B, width, 2H, 2W]
        """
        features = self.blocks(self.input_conv(latents_source))
        features = functional.pixel_shuffle(
            self.upsample(functional.silu(self.upsample_norm(features))), 2
        )
        return self.output(features)


def window_partition(tokens: torch.Tensor) -> torch.Tensor:
    """
    args:
        tokens: [N, H, W, D]
    returns:
        windows: [N, windows, WINDOW_SIZE * WINDOW_SIZE, D]
    """
    count, height, width, dim = tokens.shape
    rows, columns = height // WINDOW_SIZE, width // WINDOW_SIZE
    tokens = tokens.reshape(count, rows, WINDOW_SIZE, columns, WINDOW_SIZE, dim).permute(
        0, 1, 3, 2, 4, 5
    )
    return tokens.reshape(count, rows * columns, WINDOW_SIZE * WINDOW_SIZE, dim)


def window_merge(windows: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    args:
        windows: [N, windows, WINDOW_SIZE * WINDOW_SIZE, D]
    returns:
        tokens: [N, H, W, D]
    """
    count, _, _, dim = windows.shape
    rows, columns = height // WINDOW_SIZE, width // WINDOW_SIZE
    windows = windows.reshape(count, rows, columns, WINDOW_SIZE, WINDOW_SIZE, dim).permute(
        0, 1, 3, 2, 4, 5
    )
    return windows.reshape(count, height, width, dim)


def shifted_window_mask(height: int, width: int, shift: int, device: torch.device) -> torch.Tensor:
    """
    Swin attention mask for cyclically shifted windows: tokens attend only within their original region.

    returns:
        mask: [windows, WINDOW_SIZE ** 2, WINDOW_SIZE ** 2], dtype: torch.bool, True = attend
    """
    region = torch.zeros(height, width, device=device)
    label = 0
    for row_slice in (slice(0, -WINDOW_SIZE), slice(-WINDOW_SIZE, -shift), slice(-shift, None)):
        for column_slice in (
            slice(0, -WINDOW_SIZE),
            slice(-WINDOW_SIZE, -shift),
            slice(-shift, None),
        ):
            region[row_slice, column_slice] = label
            label += 1
    region_windows = window_partition(region[None, :, :, None])[
        0, :, :, 0
    ]  # [windows, window tokens]
    return region_windows[:, :, None] == region_windows[:, None, :]


class TransformerBlock(nn.Module):
    """
    DiT style block with adaLN-zero modulation: (shifted) window self-attention with a learned relative position
    bias and QK-norm, GELU MLP with a depthwise 3x3 convolution on the hidden features.
    """

    def __init__(self, dim: int, shift: bool, condition_width: int) -> None:
        super().__init__()
        self.heads = dim // TRANSFORMER_HEAD_DIM
        self.shift = WINDOW_SIZE // 2 if shift else 0
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(condition_width, 6 * dim))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        self.key_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        self.relative_bias = nn.Parameter(torch.zeros(self.heads, (2 * WINDOW_SIZE - 1) ** 2))
        coordinates = torch.stack(
            torch.meshgrid(torch.arange(WINDOW_SIZE), torch.arange(WINDOW_SIZE), indexing="ij")
        ).flatten(1)  # [2, window tokens]
        relative = coordinates[:, :, None] - coordinates[:, None, :] + WINDOW_SIZE - 1
        self.register_buffer(
            "relative_index", relative[0] * (2 * WINDOW_SIZE - 1) + relative[1], persistent=False
        )
        self.feed_forward_input = nn.Linear(dim, 4 * dim)
        self.feed_forward_conv = nn.Conv2d(4 * dim, 4 * dim, 3, padding=1, groups=4 * dim)
        self.feed_forward_output = nn.Linear(4 * dim, dim)

    def _attention(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        args:
            tokens: [N, H, W, D]
        returns:
            attended: [N, H, W, D]
        """
        count, height, width, dim = tokens.shape
        if self.shift:
            tokens = torch.roll(tokens, (-self.shift, -self.shift), dims=(1, 2))
        windows = window_partition(self.qkv(tokens))  # [N, windows, window tokens, 3D]
        num_windows, window_tokens = windows.shape[1], windows.shape[2]
        qkv = windows.reshape(
            count * num_windows, window_tokens, 3, self.heads, TRANSFORMER_HEAD_DIM
        ).permute(2, 0, 3, 1, 4)  # [3, N * windows, heads, t, Dh]
        if QK_NORM:
            qkv = torch.stack([self.query_norm(qkv[0]), self.key_norm(qkv[1]), qkv[2]])
        bias = self.relative_bias[:, self.relative_index].to(qkv.dtype)[None]  # [1, heads, t, t]
        if self.shift:
            mask = shifted_window_mask(height, width, self.shift, tokens.device)  # [windows, t, t]
            bias = bias.masked_fill(~mask[:, None], float("-inf"))  # [windows, heads, t, t]
            bias = bias.expand(count, -1, -1, -1, -1).reshape(
                count * num_windows, self.heads, window_tokens, window_tokens
            )
        attended = functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias)
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        attended = window_merge(self.attention_output(attended), height, width)
        if self.shift:
            attended = torch.roll(attended, (self.shift, self.shift), dims=(1, 2))
        return attended

    def _feed_forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """[B,H,W,D] tokens to a spatially mixed tensor of the same shape."""
        hidden = self.feed_forward_input(tokens).permute(0, 3, 1, 2)  # [N, hidden, H, W]
        hidden = self.feed_forward_conv(hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        args:
            tokens: [B, H, W, D]
            condition: [B, condition_width]
        returns:
            tokens: [B, H, W, D]
        """
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(condition)[
            :, None, None, :
        ].chunk(6, dim=-1)
        tokens = tokens + gate_a * self._attention(self.norm(tokens) * (1 + scale_a) + shift_a)
        return tokens + gate_f * self._feed_forward(self.norm(tokens) * (1 + scale_f) + shift_f)


class Network(nn.Module):
    """Truncate the block stack physically when loading a smaller inference path."""

    def __init__(
        self,
        depth: int,
        width: int = WIDTH,
        condition_width: int = CONDITION_DIM,
        source_width: int = SOURCE_WIDTH,
    ) -> None:
        super().__init__()
        self.conditioning = ConditioningEncoder(condition_width)
        self.input_conv = nn.Conv2d(64, width, 3, padding=1)
        self.source_encoder = SourceEncoder(source_width, width)
        self.blocks = nn.ModuleList(
            TransformerBlock(width, index % 2 == 1, condition_width) for index in range(depth)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(condition_width, 2 * width))
        self.output_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(width, 32)
        for layer in (self.output_modulation[1], self.output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def evaluate_paths(
        self,
        samples: torch.Tensor,
        sigmas: torch.Tensor,
        features: torch.Tensor,
        base: torch.Tensor,
        exits: tuple[int, ...],
    ) -> list[torch.Tensor]:
        """Noisy residual and base [B,32,H,W], times [B] in [0,1], features [B,D,H,W] to head predictions [B,32,H,W]."""
        condition = self.conditioning(sigmas)
        tokens = (self.input_conv(torch.cat((samples, base), 1)) + features).permute(0, 2, 3, 1)
        shift, scale = self.output_modulation(condition)[:, None, None].chunk(2, dim=-1)
        predictions = []
        for index, block in enumerate(self.blocks, 1):
            tokens = block(tokens, condition)
            if index in exits:
                normalized = self.output_norm(tokens) * (1 + scale) + shift
                predictions.append(self.output(normalized).permute(0, 3, 1, 2))
            if index == exits[-1]:
                break
        return predictions

    def velocity(
        self,
        samples: torch.Tensor,
        sigmas: torch.Tensor,
        features: torch.Tensor,
        base: torch.Tensor,
    ) -> torch.Tensor:
        """[B,32,H,W] noisy residual and base, [B] times and [B,D,H,W] source to [B,32,H,W] prediction."""
        return self.evaluate_paths(samples, sigmas, features, base, (len(self.blocks),))[0]


def network_at(effort: int) -> Network:
    return Network(*SIZES[effort])


def extract(effort: int, state: dict[str, torch.Tensor]) -> Network:
    """Load a single network from the jointly trained family with no extra runtime branches."""
    network = network_at(effort)
    network.load_state_dict({key: state[f"{effort}.{key}"] for key in network.state_dict()})
    return network


def project(name: str, weight: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Take a narrower parameter prefix, preserving packed modulation and attention outputs.

    A parameter [G*D,...] with G packed projections maps to [G*d,...]
    for d <= D. The remaining dimensions shrink by prefix. Shuffle phases
    are already adjacent, so the first 4d outputs retain all four phases.
    """
    if weight.shape == shape:
        return weight
    if ".qkv." in name:
        groups = 3
    elif name.startswith("output_modulation."):
        groups = 2
    elif ".modulation." in name:
        groups = 6
    else:
        groups = 1
    if groups > 1:
        weight = weight.unflatten(0, (groups, -1))[:, : shape[0] // groups].flatten(0, 1)
    return weight[tuple(slice(0, size) for size in shape)].contiguous()


def initialize(state: dict[str, torch.Tensor]) -> nn.ModuleDict:
    """Load the five-minute family state. Use either random narrow parameters or the one-call teacher's prefix."""
    model = nn.ModuleDict({str(level): extract(level, state) for level in SIZES})
    if PRUNE:
        full = model["100"].state_dict()
        for level in ("20", "5"):
            network = model[level]
            network.load_state_dict(
                {
                    name: project(name, full[name], parameter.shape)
                    for name, parameter in network.named_parameters()
                }
            )
    model["100"].requires_grad_(False)
    return model


class FixedVelocity:
    """Frozen full-width flow with one static graph per batch shape."""

    def __init__(self, parent: str, source: str) -> None:
        state = load_file(
            directory(parent)
            / "checkpoints"
            / ("model.safetensors" if parent == SCORE_PARENT else f"{PARENT_WEIGHTS}.safetensors")
        )
        if parent == SCORE_PARENT:
            teacher = network_at(100)
            teacher.load_state_dict(state)
        else:
            teacher = extract(100, state)
        self.engine = Sampler(teacher, source, dict(seed=0, temperature=1.0, shift=1.0))

    @torch.no_grad()
    def __call__(
        self, source: torch.Tensor, base: torch.Tensor, samples: torch.Tensor, sigmas: torch.Tensor
    ) -> torch.Tensor:
        """Normalized source [B,32,64,64], base and residual [B,32,128,128], times [B] in [0,1] to FP32 velocity."""
        engine = self.engine
        features = engine.model.source_encoder(source.bfloat16())
        if engine.batch != len(samples):
            engine.capture(features, base.bfloat16())
        engine.features.copy_(features)
        engine.base.copy_(base)
        engine.samples.copy_(samples)
        engine.sigmas.copy_(sigmas)
        engine.graph.replay()
        return engine.output.float()


def predict(
    model: Network,
    source: torch.Tensor,
    base: torch.Tensor,
    samples: torch.Tensor,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """[B,32,64,64] source, [B,32,128,128] base and samples, [B] times in [0,1] to full-resolution prediction."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=source.is_cuda):
        features = model.source_encoder(source)
        prediction = model.velocity(samples, sigmas, features, base)
    return prediction.float()


@torch.no_grad()
def direction(
    samples: torch.Tensor,
    current: torch.Tensor,
    sigma: torch.Tensor,
    real: torch.Tensor,
    fake: torch.Tensor,
) -> torch.Tensor:
    """Generator gradient in unit residual space, all [B,32,H,W] except [B,1,1,1] time in (0,1)."""
    denoised = current - sigma * real
    scale = (denoised - samples).abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
    return sigma * (real - fake) / scale


class Auxiliary:
    """Learn a synthetic flow for one compact generator and return its detached direction."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        """Full-width raw score checkpoint, FP32 tensors."""
        self.model = network_at(100).cuda().train()
        self.model.load_state_dict(state)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=FAKE_RATE, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        for module in self.model.modules():
            if isinstance(module, (TransformerBlock, SourceEncoder)):
                module.compile(dynamic=False)

    def gradient(
        self,
        real: FixedVelocity,
        source: torch.Tensor,
        base: torch.Tensor,
        samples: torch.Tensor,
        sigmas: torch.Tensor,
        epsilon: torch.Tensor,
        warmup: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Source [B,32,H/2,W/2], base, detached sample, noise [B,32,H,W] and [B] time to [B,32,H,W] generator direction and scalar flow loss."""
        sigma = sigmas[:, None, None, None]
        current = samples.lerp(epsilon, sigma)
        self.optimizer.zero_grad(set_to_none=True)
        estimate = predict(self.model, source, base, current, sigmas)
        fake_loss = functional.mse_loss(estimate, epsilon - samples)
        fake_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        if not warmup:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        target = real(source, base, current, sigmas)
        return direction(samples, current, sigma, target, estimate.detach()), fake_loss.detach()


def backward(
    students: nn.ModuleDict,
    paired: FixedVelocity,
    real: FixedVelocity | None,
    auxiliary: dict[str, Auxiliary],
    source: torch.Tensor,
    base: torch.Tensor,
    noise: torch.Tensor,
    random: torch.Generator,
    warmup: bool = False,
) -> torch.Tensor:
    """Source [B,32,H/2,W/2], base and noise [B,32,H,W] to [2,5] detached statistics. Both students receive the same label."""
    ones = torch.ones(len(noise), device=noise.device)
    target = noise - paired(source, base, noise, ones)
    results = []
    if real:
        sigmas = torch.rand(len(noise), device=noise.device, generator=random) * 0.96 + 0.02
        epsilon = torch.randn(noise.shape, device=noise.device, generator=random)
    for effort in ("20", "5"):
        network = students[effort]
        prediction = noise - predict(network, source, base, noise, ones)
        regression = functional.mse_loss(prediction, target)
        loss = regression * 0.5
        fake_loss = magnitude = loss.new_zeros(())
        if real:
            reference = prediction.detach()
            gradient, fake_loss = auxiliary[effort].gradient(
                real, source, base, reference, sigmas, epsilon, warmup
            )
            magnitude = gradient.square().mean().sqrt()
            loss = loss + 0.5 * functional.mse_loss(prediction, reference - gradient)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        results.append(
            torch.stack((loss.detach(), regression.detach(), magnitude, fake_loss, norm.detach()))
        )
    return torch.stack(results)


class Run(Experiment):
    steps = 1
    shift = 1.0
    efforts = tuple(SIZES)

    def __init__(self) -> None:
        """Reserve both window alignments at batch one and eight for each active width."""
        torch._dynamo.config.recompile_limit = max(
            torch._dynamo.config.recompile_limit, 4 * len(SIZES)
        )

    def get_name(self) -> str:
        return Path(__file__).stem

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Sampler:
        state = load_file(
            self.directory(smoke) / "checkpoints" / (settings["weights"] + ".safetensors")
        )
        model = extract(effort, state)
        return Sampler(model, self.source, settings)

    def train(self, smoke_mode: bool = False) -> None:
        destination = self.directory(smoke_mode)
        checkpoints = destination / "checkpoints"
        checkpoints.mkdir(exist_ok=True, parents=True)
        if not smoke_mode and (checkpoints / "model.safetensors").exists():
            raise FileExistsError(checkpoints)
        torch.manual_seed(SEED)
        torch._logging.set_logs(recompiles=True)
        data = Pairs(self.source, SEED)
        coordinates = Coordinates(self.source)
        state = load_file(directory(PARENT) / "checkpoints" / f"{PARENT_WEIGHTS}.safetensors")
        model = initialize(state).cuda().train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        count = sum(p.numel() for p in model.parameters())
        print(self.get_name(), count, DISTRIBUTION, flush=True)
        optimizer = torch.optim.AdamW(
            trainable, lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        start = time.perf_counter()
        for level in ("20", "5"):
            for module in model[level].modules():
                if isinstance(module, (TransformerBlock, SourceEncoder)):
                    module.compile(dynamic=False)
        paired = FixedVelocity(PARENT, self.source)
        real = None
        auxiliary = {}
        if DISTRIBUTION:
            real = FixedVelocity(SCORE_PARENT, self.source)
            score_state = load_file(directory(SCORE_PARENT) / "checkpoints" / "model.safetensors")
            auxiliary = {level: Auxiliary(score_state) for level in ("20", "5")}
        random = torch.Generator(device="cuda").manual_seed(SEED + 1)
        inputs, _ = data.draw(BATCH_SIZE)
        source, base = coordinates.prepare(inputs)
        backward(model, paired, None, auxiliary, source, base, torch.randn_like(base), random, True)
        optimizer.zero_grad(set_to_none=True)
        backward(model, paired, real, auxiliary, source, base, torch.randn_like(base), random, True)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        setup = time.perf_counter() - start
        print(f"Warmup {setup:.1f}s", flush=True)
        writer = None if smoke_mode else SummaryWriter(str(destination / "tensorboard"))
        torch.cuda.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        elapsed = last_time = 0.0
        step = last_step = 0
        total = torch.zeros((2, 5), device="cuda")
        maximum = torch.zeros((), device="cuda")
        moments = [300, 900, PAIRED_SECONDS, PAIRED_SECONDS + 120]
        milestones = {}
        history = []
        calls = 0
        first_refinement = None
        auxiliary_steps = 0
        start = time.perf_counter()
        while True:
            refine = elapsed >= PAIRED_SECONDS
            if refine:
                if first_refinement is None:
                    optimizer.state.clear()
                    first_refinement = step
                rate = (
                    REFINEMENT_RATE
                    * min(1.0, (step - first_refinement + 1) / 50)
                    * min(1.0, 2 * (SECONDS - elapsed) / (SECONDS - PAIRED_SECONDS))
                )
            else:
                rate = (
                    LEARNING_RATE
                    * min(1.0, (step + 1) / WARMUP)
                    * min(1.0, 2 * (1 - elapsed / PAIRED_SECONDS))
                )
            for group in optimizer.param_groups:
                group["lr"] = rate
            indices = data.random.integers(20000, size=BATCH_SIZE)
            source, base = coordinates.prepare(data.read(self.source, indices))
            noise = torch.randn_like(base)
            optimizer.zero_grad(set_to_none=True)
            metrics = backward(
                model, paired, real if refine else None, auxiliary, source, base, noise, random
            )
            calls += BATCH_SIZE * (1 + 2 * int(refine))
            auxiliary_steps += int(refine)
            optimizer.step()
            step += 1
            total += metrics
            maximum = torch.maximum(maximum, metrics[:, 4].max())
            if step % 4:
                continue
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            finished = smoke_mode or elapsed >= SECONDS
            if moments and elapsed >= moments[0] and not smoke_mode:
                minute = moments.pop(0) // 60
                label = f"minute_{minute:02d}"
                milestones[label] = dict(step=step, seconds=elapsed, teacher_evaluations=calls)
                save_file(model.state_dict(), checkpoints / f"{label}.safetensors")
            if (
                step % 100 == 0
                or step == 4
                or finished
                or step == milestones.get("minute_25", {}).get("step")
            ):
                means = (total / (step - last_step)).tolist()
                if not math.isfinite(sum(map(sum, means)) + maximum.item()):
                    raise FloatingPointError(step)
                speed = (step - last_step) * BATCH_SIZE / (elapsed - last_time)
                record = dict(
                    step=step,
                    seconds=elapsed,
                    stage=2 if refine else 1,
                    loss=0.5 * (means[0][0] + means[1][0]),
                    gradient_norm=maximum.item(),
                    rate=rate,
                    pairs_per_second=speed,
                    tokens_per_second=speed * 16384,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    teacher_evaluations=calls,
                )
                for key, values in zip(("20", "5"), means):
                    for metric, value in zip(
                        ("mse", "direction", "fake_loss", "mean_norm"), values[1:]
                    ):
                        record[f"{metric}_{key}"] = value
                history.append(record)
                if writer:
                    for key, value in record.items():
                        writer.add_scalar("train/" + key, value, step)
                print(json.dumps(record), flush=True)
                maximum.zero_()
                total.zero_()
                last_time, last_step = elapsed, step
            if finished:
                break
        if writer:
            writer.close()
        save_file(model.state_dict(), checkpoints / "model.safetensors")
        report = dict(
            parameters=count,
            trainable=sum(p.numel() for p in trainable),
            batch=BATCH_SIZE,
            seed=SEED,
            warmup_seconds=setup,
            schedule="refinement",
            parent=PARENT,
            parent_weights=PARENT_WEIGHTS,
            prune=PRUNE,
            paired_rate=LEARNING_RATE,
            refinement_rate=REFINEMENT_RATE,
            refinement_decay=True,
            real_score_parent=SCORE_PARENT if DISTRIBUTION else None,
            teacher_evaluations=calls,
            synthetic_updates=2 * auxiliary_steps,
            samples=step * BATCH_SIZE,
            history=history,
            milestones=milestones,
        )
        (destination / "train.json").write_text(json.dumps(report, indent=2))
