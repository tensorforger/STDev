import math
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as functional
import vaezip
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from interface import Upscaler

RUN_NAME = "run_0054"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIRECTORY = REPOSITORY_ROOT / "data" / "training" / "flux_1024_20k"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "outputs" / "research" / "ar01_flux2_unet" / RUN_NAME / "checkpoints"
TENSORBOARD_DIRECTORY = REPOSITORY_ROOT / "outputs" / "research" / "ar01_flux2_unet" / RUN_NAME / "tensorboard"
MODEL_FILE_NAME = "model.safetensors"

DEVICE = "cuda"
SEED = 0
LATENT_CHANNELS = 32
SCALE_FACTOR = 2

LEVEL_CHANNELS = (256, 256, 512)
LEVEL_BLOCKS = (1, 1, 1)
DECODER_LEVEL_BLOCKS = (3, 1, 1)
MIDDLE_BLOCKS = 1
CONDITION_DIM = 1024
TIME_FREQUENCY_DIM = 512
MAX_NORM_GROUPS = 32
TIMESTEP_SCALE = 1000.0
ATTENTION_HEAD_DIM = 64
CONTROL_TOKENS = 64
CONTROL_DIM = 512
CONTROL_LAYERS = 2
TEXT_EMBEDDING_DIM = 768

TRAINING_TIME_SECONDS = 30 * 60
TRAINING_STEPS = 9_000
CHECKPOINT_FRACTIONS = (0.25, 0.5, 0.75)
SMOKE_STEPS = 5
BATCH_SIZE = 16
NUM_WORKERS = 8
LEARNING_RATE = 4e-4
ADAM_BETAS = (0.9, 0.95)
WARMUP_STEPS = 100
DECAY_FRACTION = 0.3
GRADIENT_CLIP_NORM = 1.0
TRAINING_SIGMA_SHIFT = 1.0
SAMPLING_SIGMA_SHIFT = 3.0
LOG_INTERVAL_STEPS = 100
ACTIVATIONS_KEY = "activations_grid"
ACTIVATION_CHANNELS = 3072
ACTIVATION_GRID_SIZE = 64
PROJECTOR_HIDDEN_DIM = 2048
ALIGNMENT_LOSS_WEIGHT = 0.5
TRAINING_DTYPE = torch.bfloat16

NUM_SAMPLING_STEPS = 10
INFERENCE_SEED = 0
INFERENCE_DTYPE = torch.bfloat16


class LatentPairDataset(Dataset):
    """
    Full resolution latents paired with the 2x downscaled latents and the prompt embeddings.
    """

    def __init__(self, dataset_directory: Path) -> None:
        self.block_paths = sorted(dataset_directory.glob("block_*.vz.safetensors"))

    def __len__(self) -> int:
        return len(self.block_paths)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """
        returns:
            latents_full: [C, H, W], dtype: torch.float32
            latents_div_2: [C, H / 2, W / 2], dtype: torch.float32
            prompt_embeds: [77, 768], dtype: torch.float32
            encoded_activations: vaezip tensors of activations_grid without the shape entry,
                each [1, ...], decoded on the GPU in batches
        """
        encoded_block = vaezip.load(self.block_paths[index])
        latents_full, latents_div_2, prompt_embeds = (
            encoded_block[name].decode(dtype=torch.float32)[0]
            for name in ("latents_orig", "latents_div_2", "prompt_embeds")
        )
        encoded_activations = {
            name: tensor
            for name, tensor in encoded_block[ACTIVATIONS_KEY].tensors.items()
            if name != "shape"
        }
        return latents_full, latents_div_2, prompt_embeds, encoded_activations


def read_activations_codec_metadata(dataset_directory: Path) -> dict[str, str]:
    first_block_path = next(iter(sorted(dataset_directory.glob("block_*.vz.safetensors"))))
    return dict(vaezip.load(first_block_path)[ACTIVATIONS_KEY].metadata)


def decode_activations(
    encoded_activations: dict[str, torch.Tensor], metadata: dict[str, str]
) -> torch.Tensor:
    """
    args:
        encoded_activations: collated vaezip tensors, each [B, 1, ...], on the GPU
    returns:
        activations: [B, ACTIVATION_CHANNELS, ACTIVATION_GRID_SIZE, ACTIVATION_GRID_SIZE],
            dtype: torch.bfloat16
    """
    tensors = {name: tensor.flatten(0, 1) for name, tensor in encoded_activations.items()}
    batch_size = next(iter(tensors.values())).shape[0]
    tensors["shape"] = torch.tensor(
        [batch_size, ACTIVATION_CHANNELS, ACTIVATION_GRID_SIZE, ACTIVATION_GRID_SIZE],
        dtype=torch.int64,
    )
    return vaezip.EncodedTensor(tensors=tensors, metadata=metadata).decode(dtype=torch.bfloat16)


def iterate_batches(data_loader: DataLoader) -> Iterator[tuple]:
    while True:
        yield from data_loader


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """
    Moves noise levels towards pure noise for shift > 1, as in SD3.

    args:
        sigmas: [...], values: [0...1], 1 is pure noise
    returns:
        shifted_sigmas: [...], values: [0...1], 1 is pure noise
    """
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


def sample_training_sigmas(batch_size: int, device: str) -> torch.Tensor:
    """
    returns:
        sigmas: [B], values: [0...1], logit-normal distributed and shifted
    """
    return shift_sigmas(
        torch.sigmoid(torch.randn(batch_size, device=device)), TRAINING_SIGMA_SHIFT
    )


def make_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(MAX_NORM_GROUPS, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)


class ConditioningEncoder(nn.Module):
    """
    Sinusoidal embedding of the noise level followed by an MLP, plus a projection of the mean
    pooled prompt embeddings.
    """

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(TIME_FREQUENCY_DIM, CONDITION_DIM),
            nn.SiLU(),
            nn.Linear(CONDITION_DIM, CONDITION_DIM),
        )
        self.text_projection = nn.Sequential(
            nn.Linear(TEXT_EMBEDDING_DIM, CONDITION_DIM),
            nn.SiLU(),
            nn.Linear(CONDITION_DIM, CONDITION_DIM),
        )

    def forward(self, sigmas: torch.Tensor, prompt_embeds: torch.Tensor) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
            prompt_embeds: [B, 77, TEXT_EMBEDDING_DIM]
        returns:
            condition: [B, CONDITION_DIM]
        """
        weight_dtype = self.projection[0].weight.dtype
        text_condition = self.text_projection(prompt_embeds.mean(dim=1).to(weight_dtype))
        half_dim = TIME_FREQUENCY_DIM // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half_dim, device=sigmas.device, dtype=torch.float32)
            / half_dim
        )  # [half_dim]
        angles = sigmas.float()[:, None] * TIMESTEP_SCALE * frequencies[None, :]  # [B, half_dim]
        embedding = torch.cat([angles.sin(), angles.cos()], dim=1)  # [B, TIME_FREQUENCY_DIM]
        return self.projection(embedding.to(weight_dtype)) + text_condition


class ConditionedResidualBlock(nn.Module):
    """
    Residual block with the condition injected as scale and shift of the second normalization.
    The last convolution is zero initialized, so each block starts as the identity.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm_first = make_group_norm(in_channels)
        self.conv_first = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.condition_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(CONDITION_DIM, 2 * out_channels)
        )
        self.norm_second = make_group_norm(out_channels)
        self.conv_second = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        nn.init.zeros_(self.conv_second.weight)
        nn.init.zeros_(self.conv_second.bias)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, features: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        args:
            features: [B, C_in, H, W]
            condition: [B, CONDITION_DIM]
        returns:
            features: [B, C_out, H, W]
        """
        hidden = self.conv_first(functional.silu(self.norm_first(features)))
        scale, shift = self.condition_projection(condition).chunk(2, dim=1)  # [B, C_out]
        hidden = self.norm_second(hidden) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        hidden = self.conv_second(functional.silu(hidden))
        return self.skip(features) + hidden


class ResidualBlockSequence(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            ConditionedResidualBlock(in_channels if index == 0 else out_channels, out_channels)
            for index in range(num_blocks)
        )

    def forward(self, features: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            features = block(features, condition)
        return features


class ControlTransformerLayer(nn.Module):
    """
    Pre-norm transformer layer (self-attention and MLP) on the control tokens.
    """

    def __init__(self) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(CONTROL_DIM)
        self.query_key_value = nn.Linear(CONTROL_DIM, 3 * CONTROL_DIM)
        self.attention_output = nn.Linear(CONTROL_DIM, CONTROL_DIM)
        self.mlp_norm = nn.LayerNorm(CONTROL_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(CONTROL_DIM, 4 * CONTROL_DIM),
            nn.GELU(),
            nn.Linear(4 * CONTROL_DIM, CONTROL_DIM),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        args:
            tokens: [B, T, CONTROL_DIM]
        returns:
            tokens: [B, T, CONTROL_DIM]
        """
        batch_size, num_tokens, _ = tokens.shape
        heads = CONTROL_DIM // ATTENTION_HEAD_DIM
        query, key, value = (
            self.query_key_value(self.attention_norm(tokens))
            .reshape(batch_size, num_tokens, 3, heads, ATTENTION_HEAD_DIM)
            .permute(2, 0, 3, 1, 4)
        )  # [B, heads, T, D] each
        attended = functional.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(batch_size, num_tokens, CONTROL_DIM)
        tokens = tokens + self.attention_output(attended)
        return tokens + self.mlp(self.mlp_norm(tokens))


class ControlStream(nn.Module):
    """
    A fixed set of learned control tokens gathers information from the image features with
    cross-attention, mixes it globally with self-attention, and writes it back to the image
    features with cross-attention. Cost is linear in image area. The write projection is zero
    initialized, so the module starts as the identity.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.tokens = nn.Parameter(0.02 * torch.randn(CONTROL_TOKENS, CONTROL_DIM))
        self.condition_projection = nn.Linear(CONDITION_DIM, CONTROL_DIM)
        self.read_token_norm = nn.LayerNorm(CONTROL_DIM)
        self.read_query = nn.Linear(CONTROL_DIM, CONTROL_DIM)
        self.read_image_norm = make_group_norm(channels)
        self.read_key_value = nn.Conv2d(channels, 2 * CONTROL_DIM, 1)
        self.read_output = nn.Linear(CONTROL_DIM, CONTROL_DIM)
        self.layers = nn.ModuleList(ControlTransformerLayer() for _ in range(CONTROL_LAYERS))
        self.write_image_norm = make_group_norm(channels)
        self.write_query = nn.Conv2d(channels, CONTROL_DIM, 1)
        self.write_token_norm = nn.LayerNorm(CONTROL_DIM)
        self.write_key_value = nn.Linear(CONTROL_DIM, 2 * CONTROL_DIM)
        self.write_output = nn.Conv2d(CONTROL_DIM, channels, 1)
        nn.init.zeros_(self.write_output.weight)
        nn.init.zeros_(self.write_output.bias)

    def forward(self, features: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        args:
            features: [B, C, H, W]
            condition: [B, CONDITION_DIM]
        returns:
            features: [B, C, H, W]
        """
        batch_size, _, height, width = features.shape
        heads = CONTROL_DIM // ATTENTION_HEAD_DIM
        tokens = self.tokens[None] + self.condition_projection(condition)[:, None]  # [B, T, C_t]

        read_query = self.read_query(self.read_token_norm(tokens)).reshape(
            batch_size, CONTROL_TOKENS, heads, ATTENTION_HEAD_DIM
        ).transpose(1, 2)  # [B, heads, T, D]
        read_key, read_value = self.read_key_value(self.read_image_norm(features)).reshape(
            batch_size, 2, heads, ATTENTION_HEAD_DIM, height * width
        ).transpose(3, 4).unbind(1)  # [B, heads, HW, D]
        gathered = functional.scaled_dot_product_attention(read_query, read_key, read_value)
        tokens = tokens + self.read_output(
            gathered.transpose(1, 2).reshape(batch_size, CONTROL_TOKENS, CONTROL_DIM)
        )
        for layer in self.layers:
            tokens = layer(tokens)

        write_query = self.write_query(self.write_image_norm(features)).reshape(
            batch_size, heads, ATTENTION_HEAD_DIM, height * width
        ).transpose(2, 3)  # [B, heads, HW, D]
        write_key, write_value = (
            self.write_key_value(self.write_token_norm(tokens))
            .reshape(batch_size, CONTROL_TOKENS, 2, heads, ATTENTION_HEAD_DIM)
            .permute(2, 0, 3, 1, 4)
        )  # [B, heads, T, D]
        written = functional.scaled_dot_product_attention(write_query, write_key, write_value)
        written = written.transpose(2, 3).reshape(batch_size, CONTROL_DIM, height, width)
        return features + self.write_output(written)


class FeatureProjector(nn.Module):
    """
    Per position MLP mapping UNet features to the teacher activation space, training only.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(LEVEL_CHANNELS[1], PROJECTOR_HIDDEN_DIM, 1),
            nn.SiLU(),
            nn.Conv2d(PROJECTOR_HIDDEN_DIM, PROJECTOR_HIDDEN_DIM, 1),
            nn.SiLU(),
            nn.Conv2d(PROJECTOR_HIDDEN_DIM, ACTIVATION_CHANNELS, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        args:
            features: [B, LEVEL_CHANNELS[1], h, w]
        returns:
            projected: [B, ACTIVATION_CHANNELS, h, w]
        """
        return self.layers(features)


class UpscalerUNet(nn.Module):
    """
    Convolutional UNet without attention predicting the flow velocity of high resolution latents.
    Bilinearly upsampled low resolution latents are concatenated to the noisy latents.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conditioning = ConditioningEncoder()
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, LEVEL_CHANNELS[0], 3, padding=1)
        self.encoder_stages = nn.ModuleList(
            ResidualBlockSequence(LEVEL_CHANNELS[level], LEVEL_CHANNELS[level], LEVEL_BLOCKS[level])
            for level in range(len(LEVEL_CHANNELS))
        )
        self.downsamples = nn.ModuleList(
            nn.Conv2d(LEVEL_CHANNELS[level], LEVEL_CHANNELS[level + 1], 3, stride=2, padding=1)
            for level in range(len(LEVEL_CHANNELS) - 1)
        )
        self.middle_blocks = ResidualBlockSequence(
            LEVEL_CHANNELS[-1], LEVEL_CHANNELS[-1], MIDDLE_BLOCKS
        )
        last_level = len(LEVEL_CHANNELS) - 1
        self.decoder_stages = nn.ModuleList(
            ResidualBlockSequence(
                LEVEL_CHANNELS[min(level + 1, last_level)] + LEVEL_CHANNELS[level],
                LEVEL_CHANNELS[level],
                DECODER_LEVEL_BLOCKS[level],
            )
            for level in range(len(LEVEL_CHANNELS))
        )
        self.control_stream = ControlStream(LEVEL_CHANNELS[-1])
        self.output_norm = make_group_norm(LEVEL_CHANNELS[0])
        self.output_conv = nn.Conv2d(LEVEL_CHANNELS[0], LATENT_CHANNELS, 3, padding=1)
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(
        self,
        noisy_latents: torch.Tensor,
        sigmas: torch.Tensor,
        latents_low_resolution: torch.Tensor,
        prompt_embeds: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        args:
            noisy_latents: [B, C, H, W]
            sigmas: [B], values: [0...1], 1 is pure noise
            latents_low_resolution: [B, C, H / 2, W / 2]
            prompt_embeds: [B, 77, TEXT_EMBEDDING_DIM]
        returns:
            velocity: [B, C, H, W]
            features: [B, LEVEL_CHANNELS[1], h, w] for the alignment loss, only if
                return_features
        """
        condition = self.conditioning(sigmas, prompt_embeds)
        latents_upsampled = functional.interpolate(
            latents_low_resolution, size=noisy_latents.shape[-2:], mode="bilinear"
        )  # [B, C, H, W]
        features = self.input_conv(torch.cat([noisy_latents, latents_upsampled], dim=1))

        skips = []
        for level, encoder_stage in enumerate(self.encoder_stages):
            features = encoder_stage(features, condition)
            skips.append(features)
            if level < len(self.downsamples):
                features = self.downsamples[level](features)

        features = self.control_stream(self.middle_blocks(features, condition), condition)
        for level in reversed(range(len(LEVEL_CHANNELS))):
            skip = skips[level]
            features = functional.interpolate(features, size=skip.shape[-2:], mode="bilinear")
            features = self.decoder_stages[level](torch.cat([features, skip], dim=1), condition)
        velocity = self.output_conv(functional.silu(self.output_norm(features)))
        if return_features:
            return velocity, skips[1]
        return velocity


class Run0054Upscaler(Upscaler):
    """
    Step matched (TRAINING_STEPS, checkpoints at 25/50/75%) run_0043: stacked recipe, levels
    (256, 256, 512), encoder blocks (1, 1, 1), decoder blocks (3, 1, 1)
    + control stream at the middle block + REPA on level 1.
    """

    def __init__(self) -> None:
        self.model: nn.Module | None = None

    def train(self, smoke_mode: bool = False) -> None:
        torch.manual_seed(SEED)
        torch.backends.cudnn.benchmark = True
        model = UpscalerUNet().to(DEVICE)
        projector = FeatureProjector().to(DEVICE)
        compiled_model = torch.compile(model)
        compiled_projector = torch.compile(projector)
        trained_parameters = list(model.parameters()) + list(projector.parameters())
        optimizer = torch.optim.AdamW(trained_parameters, lr=LEARNING_RATE, betas=ADAM_BETAS)
        activations_metadata = read_activations_codec_metadata(DATASET_DIRECTORY)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0 / WARMUP_STEPS, total_iters=WARMUP_STEPS
        )
        data_loader = DataLoader(
            LatentPairDataset(DATASET_DIRECTORY),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        print(f"{RUN_NAME}: {parameter_count / 1e6:.2f}M parameters", flush=True)

        summary_writer = None if smoke_mode else SummaryWriter(str(TENSORBOARD_DIRECTORY))
        model.train()
        batches = iterate_batches(data_loader)
        training_start_time = None
        step = 0
        checkpoint_steps = {round(fraction * TRAINING_STEPS) for fraction in CHECKPOINT_FRACTIONS}
        loss_sum = torch.zeros((), device=DEVICE)
        alignment_loss_sum = torch.zeros((), device=DEVICE)
        for batch in batches:
            latents_full, latents_div_2, prompt_embeds = (
                tensor.to(DEVICE, non_blocking=True) for tensor in batch[:3]
            )  # [B, C, H, W], [B, C, H / 2, W / 2], [B, 77, 768]
            teacher_activations = decode_activations(
                {name: tensor.to(DEVICE, non_blocking=True) for name, tensor in batch[3].items()},
                activations_metadata,
            )  # [B, ACTIVATION_CHANNELS, H / 2, W / 2]
            noise = torch.randn_like(latents_full)  # [B, C, H, W]
            sigmas = sample_training_sigmas(latents_full.shape[0], DEVICE)  # [B]
            blend = sigmas[:, None, None, None]
            noisy_latents = (1.0 - blend) * latents_full + blend * noise

            with torch.autocast(DEVICE, dtype=TRAINING_DTYPE):
                velocity, features = compiled_model(
                    noisy_latents, sigmas, latents_div_2, prompt_embeds, return_features=True
                )
                projected = compiled_projector(features)
            flow_loss = functional.mse_loss(velocity.float(), noise - latents_full)
            alignment_loss = 1.0 - functional.cosine_similarity(
                projected.float(), teacher_activations.float(), dim=1
            ).mean()
            loss = flow_loss + ALIGNMENT_LOSS_WEIGHT * alignment_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained_parameters, GRADIENT_CLIP_NORM)
            optimizer.step()
            warmup_scheduler.step()
            if training_start_time is not None:
                remaining_fraction = 1.0 - step / TRAINING_STEPS
                decay_factor = min(1.0, max(0.0, remaining_fraction) / DECAY_FRACTION)
                warmup_factor = min(1.0, (step + 1) / WARMUP_STEPS)
                for parameter_group in optimizer.param_groups:
                    parameter_group["lr"] = LEARNING_RATE * warmup_factor * decay_factor

            if training_start_time is None:
                torch.cuda.synchronize()
                training_start_time = time.perf_counter()
                continue

            step += 1
            loss_sum += flow_loss.detach()
            alignment_loss_sum += alignment_loss.detach()
            elapsed_seconds = time.perf_counter() - training_start_time
            if step % LOG_INTERVAL_STEPS == 0:
                mean_loss = loss_sum.item() / LOG_INTERVAL_STEPS
                mean_alignment_loss = alignment_loss_sum.item() / LOG_INTERVAL_STEPS
                print(
                    f"step {step} loss {mean_loss:.4f} alignment {mean_alignment_loss:.4f} "
                    f"elapsed {elapsed_seconds:.0f}s",
                    flush=True,
                )
                if summary_writer is not None:
                    summary_writer.add_scalar("train/loss", mean_loss, step)
                    summary_writer.add_scalar("train/alignment_loss", mean_alignment_loss, step)
                loss_sum.zero_()
                alignment_loss_sum.zero_()

            if not smoke_mode and step in checkpoint_steps:
                OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
                checkpoint_path = OUTPUT_DIRECTORY / f"checkpoint_{step:06d}.safetensors"
                save_file(model.state_dict(), str(checkpoint_path))

            if smoke_mode:
                is_finished = step >= SMOKE_STEPS
            else:
                is_finished = (
                    step >= TRAINING_STEPS or elapsed_seconds >= TRAINING_TIME_SECONDS
                )
            if is_finished:
                break

        if summary_writer is not None:
            summary_writer.close()
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        save_file(model.state_dict(), str(OUTPUT_DIRECTORY / MODEL_FILE_NAME))
        print(f"{RUN_NAME}: saved weights after {step} steps to {OUTPUT_DIRECTORY}", flush=True)

    def prepare_to_benchmark(self) -> None:
        model = UpscalerUNet()
        model.load_state_dict(load_file(str(OUTPUT_DIRECTORY / MODEL_FILE_NAME)))
        self.model = model.to(DEVICE, INFERENCE_DTYPE).eval().requires_grad_(False)

    def compile(self) -> None:
        self.model = torch.compile(self.model, mode="reduce-overhead")

    @torch.no_grad()
    def upscale(self, tensor: torch.Tensor, prompt_embeds: torch.Tensor) -> torch.Tensor:
        """
        args:
            tensor: [B, C, H_lr, W_lr], dtype = float32 (or float16, bfloat16), device = "cuda"
            prompt_embeds: [B, 77, 768], dtype = float32, SDXL text encoder embeddings
        returns:
            tensor: [B, C, H_lr * SCALE_FACTOR, W_lr * SCALE_FACTOR], same dtype as the input
        """
        batch_size, channels, height, width = tensor.shape
        generator = torch.Generator(device=tensor.device).manual_seed(INFERENCE_SEED)
        latents = torch.randn(
            (batch_size, channels, height * SCALE_FACTOR, width * SCALE_FACTOR),
            generator=generator,
            device=tensor.device,
        )  # [B, C, H_hr, W_hr], dtype: torch.float32
        latents_low_resolution = tensor.to(INFERENCE_DTYPE)
        prompt_embeds = prompt_embeds.to(INFERENCE_DTYPE)
        sampling_sigmas = shift_sigmas(
            torch.linspace(1.0, 0.0, NUM_SAMPLING_STEPS + 1, device=tensor.device),
            SAMPLING_SIGMA_SHIFT,
        )
        for current_sigma, next_sigma in zip(sampling_sigmas[:-1], sampling_sigmas[1:]):
            velocity = self.model(
                latents.to(INFERENCE_DTYPE),
                current_sigma.expand(batch_size),
                latents_low_resolution,
                prompt_embeds,
            )
            latents = latents + (next_sigma - current_sigma) * velocity.float()
        return latents.to(tensor.dtype)

    @torch.no_grad()
    def single_forward(self, tensor: torch.Tensor, prompt_embeds: torch.Tensor) -> torch.Tensor:
        """
        args:
            tensor: [B, C, H_lr, W_lr], dtype = float32 (or float16, bfloat16), device = "cuda"
            prompt_embeds: [B, 77, 768], dtype = float32
        returns:
            velocity: [B, C, H_lr * SCALE_FACTOR, W_lr * SCALE_FACTOR], dtype: INFERENCE_DTYPE
        """
        batch_size, channels, height, width = tensor.shape
        noisy_latents = torch.randn(
            (batch_size, channels, height * SCALE_FACTOR, width * SCALE_FACTOR),
            device=tensor.device,
            dtype=INFERENCE_DTYPE,
        )
        sigmas = torch.ones(batch_size, device=tensor.device)
        return self.model(
            noisy_latents,
            sigmas,
            tensor.to(INFERENCE_DTYPE),
            prompt_embeds.to(INFERENCE_DTYPE),
        )

    def get_name(self) -> str:
        return RUN_NAME
