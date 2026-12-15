"""One-step student refinement with conditional distribution matching or paired endpoint regression."""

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

WIDTH = 128
DEPTH = 6
SOURCE_WIDTH = 64
PREDICT_ENDPOINT = True
SCHEDULE = "full"
SEED = 117
PARENT = "run_0015"
SCORE_PARENT = "run_0000"
PAIRED_PARENT = "run_0009"
PAIR_WEIGHT = 1.0
FAKE_UPDATES = 0
DISTRIBUTION_WEIGHT = 1.0
BATCH_SIZE = 4
LEARNING_RATE = 5e-05
FAKE_RATE = 0.0001
WARMUP = 50
STUDENT_STEPS = 1
SECONDS = 1800
LATENT_CHANNELS = 32
TRANSFORMER_HEAD_DIM = 64
QK_NORM = True
CONDITION_NORM = True
SOURCE_ENCODER_BLOCKS = 2
CONDITION_DIM = 192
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


class FixedVelocity:
    """Frozen full-width flow with one static graph per batch shape."""

    def __init__(self, parent: str, source: str) -> None:
        teacher = Network(12, 384, 512, 384)
        teacher.load_state_dict(load_file(directory(parent) / "checkpoints" / "model.safetensors"))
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
    with torch.autocast("cuda", dtype=torch.bfloat16):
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


class Distiller:
    """Match the conditional student distribution, with an optional paired RF target."""

    def __init__(self, model: Network, source: str) -> None:
        self.model = model
        self.source = source
        self.coordinates = Coordinates(source)
        self.data = Pairs(source, SEED)
        self.auxiliary_data = Pairs(source, SEED + 1)
        self.random = torch.Generator(device="cuda").manual_seed(SEED)
        self.auxiliary_random = torch.Generator(device="cuda").manual_seed(SEED + 1)
        self.paired = FixedVelocity(PAIRED_PARENT, source) if PAIR_WEIGHT else None
        self.real = FixedVelocity(SCORE_PARENT, source) if FAKE_UPDATES else None
        if FAKE_UPDATES:
            self.fake = Network(12, 384, 512, 384).cuda().train()
            self.fake.load_state_dict(
                load_file(directory(SCORE_PARENT) / "checkpoints" / "model.safetensors")
            )
            self.optimizer = torch.optim.AdamW(
                self.fake.parameters(),
                lr=FAKE_RATE,
                betas=(0.9, 0.95),
                weight_decay=0.01,
                fused=True,
            )
            for module in self.fake.modules():
                if isinstance(module, (TransformerBlock, SourceEncoder)):
                    module.compile(dynamic=False)

    def update(self, generator_step: bool, warmup: bool = False) -> torch.Tensor:
        """Accumulate student gradients and fit the synthetic score. Return five scalar statistics [5]."""
        data = self.data if generator_step else self.auxiliary_data
        random = self.random if generator_step else self.auxiliary_random
        indices = data.random.integers(20000, size=BATCH_SIZE)
        source, base = self.coordinates.prepare(data.read(self.source, indices))
        noise = torch.randn(base.shape, device=base.device, generator=random)
        ones = torch.ones(len(source), device=noise.device)
        with torch.set_grad_enabled(generator_step):
            prediction = predict(self.model, source, base, noise, ones)
            samples = prediction if PREDICT_ENDPOINT else noise - prediction
        reference = samples.detach()
        zero = torch.zeros((), device=base.device)
        fake_loss = fake_norm = paired_loss = magnitude = loss = zero
        if self.real:
            sigmas = (
                torch.rand(len(source), device=base.device, generator=self.auxiliary_random) * 0.96
                + 0.02
            )
            sigma = sigmas[:, None, None, None]
            epsilon = torch.randn(
                reference.shape, device=base.device, generator=self.auxiliary_random
            )
            current = reference.lerp(epsilon, sigma)
            self.optimizer.zero_grad(set_to_none=True)
            velocity = predict(self.fake, source, base, current, sigmas)
            fake_loss = functional.mse_loss(velocity, epsilon - reference)
            fake_loss.backward()
            fake_norm = nn.utils.clip_grad_norm_(self.fake.parameters(), 1.0)
            if not warmup:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            if generator_step:
                real_velocity = self.real(source, base, current, sigmas)
                gradient = direction(reference, current, sigma, real_velocity, velocity.detach())
                magnitude = gradient.square().mean().sqrt()
                loss = (
                    0.5 * DISTRIBUTION_WEIGHT * functional.mse_loss(samples, reference - gradient)
                )
        if generator_step:
            if self.paired:
                target = noise - self.paired(source, base, noise, ones)
                paired_loss = functional.mse_loss(samples, target)
                loss = loss + 0.5 * PAIR_WEIGHT * paired_loss
            loss.backward()
        return torch.stack(
            (loss.detach(), paired_loss.detach(), magnitude, fake_loss.detach(), fake_norm.detach())
        )


class EndpointSampler(Sampler):
    """Use a predicted clean residual directly, avoiding noise subtraction in bf16."""

    @torch.no_grad()
    def __call__(self, inputs: torch.Tensor, steps: int) -> torch.Tensor:
        """Source [B,32,64,64] to raw Ay means [B,32,128,128] on CUDA in FP32."""
        if steps != 1:
            raise ValueError("This student directly predicts a single endpoint")
        source, base = self.coordinates.prepare(inputs)
        features = self.model.source_encoder(source.bfloat16())
        if self.batch != len(inputs):
            self.capture(features, base.bfloat16())
        self.features.copy_(features)
        self.base.copy_(base)
        generator = torch.Generator(device="cuda").manual_seed(self.settings["seed"])
        noise = torch.randn(base.shape, device="cuda", generator=generator)
        self.samples.copy_(noise * self.settings["temperature"])
        self.sigmas.fill_(1)
        self.graph.replay()
        return self.coordinates.restore(self.output.float(), base)


class Run(Experiment):
    steps = STUDENT_STEPS
    shift = 1.0
    efforts = (DEPTH,) if SCHEDULE == "full" else (DEPTH, 4, 1)

    def get_name(self) -> str:
        return Path(__file__).stem

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Sampler:
        if not 1 <= effort <= DEPTH:
            raise ValueError(effort)
        model = Network(effort)
        state = load_file(
            self.directory(smoke) / "checkpoints" / (settings["weights"] + ".safetensors")
        )
        model.load_state_dict({key: state[key] for key in model.state_dict()})
        factory = EndpointSampler if PREDICT_ENDPOINT else Sampler
        return factory(model, self.source, settings)

    def train(self, smoke_mode: bool = False) -> None:
        destination = self.directory(smoke_mode)
        checkpoints = destination / "checkpoints"
        checkpoints.mkdir(exist_ok=True, parents=True)
        if not smoke_mode and (checkpoints / "model.safetensors").exists():
            raise FileExistsError(checkpoints)
        torch.manual_seed(SEED)
        torch._logging.set_logs(recompiles=True)
        model = Network(DEPTH).cuda().train()
        model.load_state_dict(load_file(directory(PARENT) / "checkpoints" / "model.safetensors"))
        count = sum(p.numel() for p in model.parameters())
        print(self.get_name(), count, SCHEDULE, flush=True)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        start = time.perf_counter()
        for module in model.modules():
            if isinstance(module, (TransformerBlock, SourceEncoder)):
                module.compile(dynamic=False)
        trainer = Distiller(model, self.source)
        if FAKE_UPDATES > 1:
            trainer.update(False, warmup=True)
        trainer.update(True, warmup=True)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        setup = time.perf_counter() - start
        print(f"Warmup {setup:.1f}s", flush=True)
        writer = None if smoke_mode else SummaryWriter(str(destination / "tensorboard"))
        torch.cuda.reset_peak_memory_stats()
        elapsed = last_time = 0.0
        step = last_step = 0
        history = []
        total = torch.zeros(5, device="cuda")
        maximum = torch.zeros((), device="cuda")
        milestones = [300, 900]
        start = time.perf_counter()
        while True:
            rate = (
                LEARNING_RATE
                * min(1.0, (step + 1) / WARMUP)
                * min(1.0, 2 * (1 - elapsed / SECONDS))
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            for _ in range(FAKE_UPDATES - 1):
                total[3:] += trainer.update(False)[3:]
            total += trainer.update(True)
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            maximum = torch.maximum(maximum, norm.detach())
            step += 1
            if step % 4:
                continue
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            finished = smoke_mode or elapsed >= SECONDS
            if milestones and elapsed >= milestones[0] and not smoke_mode:
                minute = milestones.pop(0) // 60
                save_file(model.state_dict(), checkpoints / f"minute_{minute:02d}.safetensors")
            if step % 100 == 0 or step == 4 or finished:
                means = (total / (step - last_step)).tolist()
                if not math.isfinite(sum(means) + maximum.item()):
                    raise FloatingPointError(step)
                speed = (step - last_step) * BATCH_SIZE / (elapsed - last_time)
                record = dict(
                    step=step,
                    seconds=elapsed,
                    loss=means[0],
                    paired_mse=means[1],
                    direction_rms=means[2],
                    fake_loss=means[3] / max(FAKE_UPDATES, 1),
                    fake_gradient_norm=means[4] / max(FAKE_UPDATES, 1),
                    gradient_norm=maximum.item(),
                    rate=rate,
                    pairs_per_second=speed,
                    tokens_per_second=speed * 16384,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                history.append(record)
                if writer:
                    for key, value in record.items():
                        writer.add_scalar("train/" + key, value, step)
                print(json.dumps(record), flush=True)
                total.zero_()
                maximum.zero_()
                last_time, last_step = elapsed, step
            if finished:
                break
        if writer:
            writer.close()
        save_file(model.state_dict(), checkpoints / "model.safetensors")
        report = dict(
            parameters=count,
            batch=BATCH_SIZE,
            seed=SEED,
            warmup_seconds=setup,
            schedule=SCHEDULE,
            endpoint=PREDICT_ENDPOINT,
            parent=PARENT,
            paired_parent=PAIRED_PARENT if PAIR_WEIGHT else None,
            real_score_parent=SCORE_PARENT if FAKE_UPDATES else None,
            teacher_evaluations=step
            * BATCH_SIZE
            * (int(bool(PAIR_WEIGHT)) + int(bool(FAKE_UPDATES))),
            fake_updates=FAKE_UPDATES * step,
            samples=step * BATCH_SIZE,
            history=history,
        )
        (destination / "train.json").write_text(json.dumps(report, indent=2))
