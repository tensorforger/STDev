"""Online rectified-flow distillation from a matched-resolution translator into AyVAE."""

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
SCHEDULE = "full"
SEED = 116
PARENT = "run_0016"
WEIGHTS = "minute_05"
TEACHER_STEPS = 4
TEACHER_SHIFT = 1.25
TEACHER_CORRECTION = 0.55
STUDENT_STEPS = 1
REUSE = 1
SOURCE = "qwen"
PACK = False
SAME_GRID = False
INPUT_CHANNELS = 64
BOUNDARIES_ONLY = False
BATCH_SIZE = 4
LEARNING_RATE = 0.0003
WARMUP = 50
SECONDS = 1800
LATENT_CHANNELS = 32
TRANSFORMER_HEAD_DIM = 64
MLP_HIDDEN = 4 * WIDTH
QK_NORM = True
CONDITION_NORM = True
SOURCE_ENCODER_BLOCKS = 2
CONDITION_DIM = 512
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

    def __init__(self) -> None:
        super().__init__()
        self.sigma_projection = nn.Sequential(
            nn.Linear(FREQUENCY_DIM, CONDITION_DIM),
            nn.SiLU(),
            nn.Linear(CONDITION_DIM, CONDITION_DIM),
        )

    def forward(self, sigmas: torch.Tensor) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
        returns:
            condition: [B, CONDITION_DIM]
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
    Process Qwen, packed FLUX.2 or same-grid FLUX.2 codes to 128² features.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(INPUT_CHANNELS, channels, 3, padding=1)
        self.blocks = nn.Sequential(
            *(PlainResidualBlock(channels) for _ in range(SOURCE_ENCODER_BLOCKS))
        )
        self.upsample_norm = make_group_norm(channels)
        self.upsample = nn.Conv2d(channels, channels if SAME_GRID else 4 * channels, 3, padding=1)
        self.output = nn.Conv2d(channels, WIDTH, 1)

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: normalized Qwen [B,64,64,64] or FLUX.2 [B,32,128,128]
        returns:
            features: [B, WIDTH, 128, 128]
        """
        if PACK:
            latents_source = functional.pixel_unshuffle(latents_source, 2)
        features = self.blocks(self.input_conv(latents_source))
        features = self.upsample(functional.silu(self.upsample_norm(features)))
        if not SAME_GRID:
            features = functional.pixel_shuffle(features, 2)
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

    def __init__(self, dim: int, shift: bool) -> None:
        super().__init__()
        self.heads = dim // TRANSFORMER_HEAD_DIM
        self.shift = WINDOW_SIZE // 2 if shift else 0
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(CONDITION_DIM, 6 * dim))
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
        self.feed_forward_input = nn.Linear(dim, MLP_HIDDEN)
        self.feed_forward_conv = nn.Conv2d(MLP_HIDDEN, MLP_HIDDEN, 3, padding=1, groups=MLP_HIDDEN)
        self.feed_forward_output = nn.Linear(MLP_HIDDEN, dim)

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
            condition: [B, CONDITION_DIM]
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

    def __init__(self, depth: int) -> None:
        super().__init__()
        self.conditioning = ConditioningEncoder()
        self.input_conv = nn.Conv2d(64, WIDTH, 3, padding=1)
        self.source_encoder = SourceEncoder(SOURCE_WIDTH)
        self.blocks = nn.ModuleList(
            TransformerBlock(WIDTH, index % 2 == 1) for index in range(depth)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(CONDITION_DIM, 2 * WIDTH))
        self.output_norm = nn.LayerNorm(WIDTH, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(WIDTH, 32)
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
        """Noisy residual and base [B,32,H,W], times [B] in [0,1], features [B,D,H,W] to velocities [B,32,H,W]."""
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
        """[B,32,H,W] noisy residual and base, [B] times and [B,D,H,W] source to [B,32,H,W] velocity."""
        return self.evaluate_paths(samples, sigmas, features, base, (len(self.blocks),))[0]


def paths(step: int) -> tuple[int, ...]:
    if SCHEDULE == "cycle":
        return ((DEPTH,), (4,), (DEPTH,), (1,))[step % 4]
    if SCHEDULE == "joint":
        return 1, 4, DEPTH
    return (DEPTH,)


class PairsFromTeacher:
    """Charge teacher trajectories to the same clock, including every refresh."""

    def __init__(self, teacher: Network, source_name: str) -> None:
        self.engine = Sampler(
            teacher, source_name, dict(shift=TEACHER_SHIFT, temperature=1.0, seed=0)
        )
        self.queries = 0

    @torch.no_grad()
    def generate(
        self, source: torch.Tensor, base: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Normalized [B,C,H,W] source and [B,32,128,128] HR base and noise to same-size standardized residual."""
        engine = self.engine
        features = engine.model.source_encoder(source.bfloat16())
        if engine.batch != len(noise):
            engine.capture(features, base.bfloat16())
        engine.features.copy_(features)
        engine.base.copy_(base)
        times = torch.linspace(1.0, 0.0, TEACHER_STEPS + 1, device=noise.device)
        times = TEACHER_SHIFT * times / (1 + (TEACHER_SHIFT - 1) * times)
        residual = noise.clone()
        previous = previous_delta = None
        for current, delta in zip(times[:-1], times.diff()):
            engine.samples.copy_(residual)
            engine.sigmas.copy_(current.expand(len(source)))
            engine.graph.replay()
            velocity = engine.output.to(torch.float32, copy=True)
            estimate = velocity
            if previous is not None and TEACHER_CORRECTION:
                estimate = velocity + TEACHER_CORRECTION * (delta / previous_delta) * (
                    velocity - previous
                )
            residual.add_(delta * estimate)
            previous, previous_delta = velocity, delta
        self.queries += len(source) * TEACHER_STEPS
        return residual


def objective(
    model: Network,
    source: torch.Tensor,
    base: torch.Tensor,
    clean: torch.Tensor,
    noise: torch.Tensor,
    step: int,
) -> torch.Tensor:
    """Source [B,C,H,W], base, teacher endpoint and noise [B,32,128,128] to scalar FP32 loss."""
    sigmas = torch.ones(len(source), device=noise.device)
    if STUDENT_STEPS == 2:
        sigmas[::2] = 0.5
    samples = clean.lerp(noise, sigmas[:, None, None, None]) if STUDENT_STEPS > 1 else noise
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = model.source_encoder(source)
        predictions = model.evaluate_paths(samples, sigmas, features, base, paths(step))
    losses = [functional.mse_loss(prediction.float(), noise - clean) for prediction in predictions]
    if len(losses) == 1:
        return losses[0]
    return 0.25 * losses[0] + 0.25 * losses[1] + 0.5 * losses[2]


class Run(Experiment):
    source = SOURCE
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
        model = Network(DEPTH).cuda().train()
        state = load_file(directory(PARENT) / "checkpoints" / f"{WEIGHTS}.safetensors")
        model.load_state_dict(state)
        if BOUNDARIES_ONLY:
            model.conditioning.requires_grad_(False)
            model.blocks.requires_grad_(False)
        trainable = [p for p in model.parameters() if p.requires_grad]
        teacher = Network(DEPTH)
        teacher.load_state_dict(state)
        generator = PairsFromTeacher(teacher, self.source)
        count = sum(p.numel() for p in model.parameters())
        print(self.get_name(), count, SCHEDULE, flush=True)
        optimizer = torch.optim.AdamW(
            trainable, lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        start = time.perf_counter()
        for module in model.modules():
            if isinstance(module, (TransformerBlock, SourceEncoder)):
                module.compile(dynamic=False)
        inputs, _ = data.draw(BATCH_SIZE)
        source, base = coordinates.prepare(inputs)
        noise = torch.randn_like(base)
        clean = generator.generate(source, base, noise)
        objective(model, source, base, clean, noise, 0).backward()
        generator.queries = 0
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        setup = time.perf_counter() - start
        print(f"Warmup {setup:.1f}s", flush=True)
        writer = None if smoke_mode else SummaryWriter(str(destination / "tensorboard"))
        torch.cuda.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        elapsed = last_time = 0.0
        step = last_step = 0
        history = []
        total = torch.zeros((), device="cuda")
        maximum = torch.zeros_like(total)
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
            if step % REUSE == 0:
                indices = data.random.integers(20000, size=BATCH_SIZE)
                inputs = data.read(self.source, indices)
                source, base = coordinates.prepare(inputs)
                noise = torch.randn_like(base)
                clean = generator.generate(source, base, noise)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, source, base, clean, noise, step)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total += loss.detach()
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
            if step % 200 == 0 or step == 4 or finished:
                mean = total.item() / (step - last_step)
                if not math.isfinite(mean + maximum.item()):
                    raise FloatingPointError(step)
                speed = (step - last_step) * BATCH_SIZE / (elapsed - last_time)
                record = dict(
                    step=step,
                    seconds=elapsed,
                    loss=mean,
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
            parent=PARENT,
            parent_weights=WEIGHTS,
            source=SOURCE,
            same_grid=SAME_GRID,
            trainable=sum(p.numel() for p in trainable),
            teacher_steps=TEACHER_STEPS,
            teacher_shift=TEACHER_SHIFT,
            teacher_correction=TEACHER_CORRECTION,
            teacher_evaluations=generator.queries,
            reuse=REUSE,
            samples=step * BATCH_SIZE,
            history=history,
        )
        (destination / "train.json").write_text(json.dumps(report, indent=2))
