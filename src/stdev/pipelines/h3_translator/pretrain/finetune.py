"""
Short single GPU fine-tunes of the pretrained H3 -> FLUX.2 translator (`h3_translator_v1`, raw weights, step 50,590),
one orthogonal change per run, to see which one changes the colour glitches (judged visually by the user):

- "mlp_base": residual over a non-linear base: the autoresearch_7 linear fit plus the frozen 0.7M conv MLP of
  autoresearch_7 run_0003 (same 3x3 receptive field), with its residual statistics (`ModelConfig.base_mlp_hidden`).
- "resolutions": whole full resolution 4KLSDB photos (5936x3952) resized (INTER_AREA, no crop) to a random area of
  0.6-4.2 MP and a random aspect (original x U[0.8, 1.25], clipped to [0.5, 2]), sides multiples of 64 px, encoded
  online on the training GPU (H3 bf16 batched tiles as in the pretrain, FLUX.2 bf16), batch 1.
- "input_noise": the cached 1024 data with Gaussian noise on the H3 input latents (half of the samples,
  std U[0, 0.15] in normalized units; the linear base sees the noisy latents, the target stays clean).
- "random_init": the cached 1024 data, all parameters freshly initialized (buffers kept), higher LR.

Common (pretrain regime without compile): flow on the normalized residual, training sigma logit-normal shift 2, Immerkaer
hff of the target with 10% dropout, AdamW (0.9, 0.95), wd 0.05, clip 1, bf16 autocast, warmup, constant LR, linear
decay to zero over the last DECAY_FRACTION of the time. Cached data: `data/training/ar7_4klsdb_20k` (20k 4KLSDB 1024
center crops, clean H3 input; no ReLAION, no input corruption, no 512 bucket).

The final checkpoint has the pretrain format (`model`, `ema` = raw parameters, `model_config`, `residual_mean`,
`architecture`, `state.step`) and is uploaded to `s3://checkpoints/<run name>/`, so
`python scripts/storage/export_checkpoint.py --run <run name> --weights raw` converts it for ComfyUI.

    CUDA_VISIBLE_DEVICES=0 python -m stdev.pipelines.h3_translator.pretrain.finetune --variant mlp_base --run-name h3_ft_mlp_base
"""

import argparse
import json
import math
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import (
    ENV_PATH,
    RESEARCH_OUTPUTS_DIRECTORY,
    SOURCES_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    TRAINING_RUNS_DIRECTORY,
)
from stdev.pipelines.flux2.model import shift_sigmas
from stdev.pipelines.h3_translator.model import H3TranslatorTransformer
from stdev.pipelines.h3_translator.pretrain.config import (
    ADAM_BETAS,
    FLUX_VAE_DIRECTORY,
    GRADIENT_CLIP_NORM,
    H3_VAE_DIRECTORY,
    HFF_DROPOUT_PROBABILITY,
    MODEL,
    TRAINING_SIGMA_SHIFT,
    WEIGHT_DECAY,
)

BASE_CHECKPOINT_PATH = TRAINING_RUNS_DIRECTORY / "base" / "checkpoint_000050590.pt"
RUNS_DIRECTORY = TRAINING_RUNS_DIRECTORY
CACHED_DATASET_DIRECTORY = TRAINING_DATA_DIRECTORY / "ar7_4klsdb_20k"
RAW_IMAGE_DIRECTORY = SOURCES_DIRECTORY / "4klsdb_raw_jpeg"
AR7_DIRECTORY = RESEARCH_OUTPUTS_DIRECTORY / "ar07_mean_bases"
MLP_BASE_HIDDEN = 512
UPLOAD_BUCKET = "checkpoints"
DEVICE = "cuda"
SEED = 0

VARIANTS = ("mlp_base", "resolutions", "input_noise", "random_init")
TRAINING_MINUTES = 30.0
DECAY_FRACTION = 0.3
FINE_TUNE_LEARNING_RATE = 1e-4
RANDOM_INIT_LEARNING_RATE = 4e-4
FINE_TUNE_WARMUP_STEPS = 200
RANDOM_INIT_WARMUP_STEPS = 1000
CACHED_BATCH_SIZE = 4
CHECKPOINTED_BLOCKS = 18
NUM_WORKERS = 8
LOG_INTERVAL_STEPS = 50

INPUT_NOISE_PROBABILITY = 0.5
INPUT_NOISE_MAX_STD = 0.15

RESOLUTION_MIN_MEGAPIXELS = 0.6
RESOLUTION_MAX_MEGAPIXELS = 4.2
ASPECT_JITTER = (0.8, 1.25)
ASPECT_LIMITS = (0.5, 2.0)
SIDE_MULTIPLE = 64
MIN_SIDE = 256


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--minutes", type=float, default=TRAINING_MINUTES)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--checkpointed-blocks", type=int, default=CHECKPOINTED_BLOCKS)
    return parser.parse_args()


class CachedPairs(Dataset):
    """
    Infinite random stream of cached (H3 latent, FLUX.2 latent, hff) training samples at 1024 px.
    """

    def __init__(self) -> None:
        done = None
        for path in sorted(CACHED_DATASET_DIRECTORY.glob("done_*.npy")):
            done = np.load(path) if done is None else done | np.load(path)
        self.rows = np.flatnonzero(done)
        self.hff = np.load(CACHED_DATASET_DIRECTORY / "hff.npy")
        self.arrays: dict[str, np.ndarray] | None = None

    def __len__(self) -> int:
        return 1_000_000_000

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """
        returns:
            latents_h3: [24, 64, 64], latents_flux2: [32, 128, 128], hff: [], dtype: torch.float32
        """
        if self.arrays is None:
            self.arrays = {
                name: np.load(CACHED_DATASET_DIRECTORY / f"{name}.npy", mmap_mode="r")
                for name in ("latents_h3", "latents_flux2")
            }
        row = int(self.rows[np.random.default_rng([SEED, index]).integers(0, len(self.rows))])
        return {
            "latents_h3": torch.from_numpy(np.array(self.arrays["latents_h3"][row], dtype=np.float32)),
            "latents_flux2": torch.from_numpy(np.array(self.arrays["latents_flux2"][row], dtype=np.float32)),
            "hff": torch.tensor(float(self.hff[row])),
        }


def random_resolution(width: int, height: int, generator: random.Random) -> tuple[int, int]:
    """
    returns:
        (target width, target height): random area and jittered aspect, multiples of SIDE_MULTIPLE
    """
    area = math.exp(generator.uniform(math.log(RESOLUTION_MIN_MEGAPIXELS), math.log(RESOLUTION_MAX_MEGAPIXELS))) * 1e6
    aspect = min(max(width / height * generator.uniform(*ASPECT_JITTER), ASPECT_LIMITS[0]), ASPECT_LIMITS[1])
    target_width = max(MIN_SIDE, round(math.sqrt(area * aspect) / SIDE_MULTIPLE) * SIDE_MULTIPLE)
    target_height = max(MIN_SIDE, round(math.sqrt(area / aspect) / SIDE_MULTIPLE) * SIDE_MULTIPLE)
    return target_width, target_height


class ResizedPhotos(IterableDataset):
    """
    Endless stream of whole full resolution photos resized to a random resolution (no crop).
    """

    def __init__(self) -> None:
        self.paths = sorted(RAW_IMAGE_DIRECTORY.glob("*.jpg"))

    def __iter__(self):  # noqa: ANN204
        worker = get_worker_info()
        generator = random.Random(SEED * 1000 + (worker.id if worker is not None else 0))
        while True:
            image = cv2.imread(str(generator.choice(self.paths)), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            target_width, target_height = random_resolution(width, height, generator)
            interpolation = cv2.INTER_AREA if target_width * target_height < width * height else cv2.INTER_CUBIC
            resized = cv2.resize(image, (target_width, target_height), interpolation=interpolation)
            yield torch.from_numpy(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))  # [H, W, 3] uint8


class OnlineEncoder:
    """
    H3 (released tiling, bf16 batched tiles as in the pretrain producer) and FLUX.2 (bf16) encoding plus hff of pixels.
    """

    def __init__(self) -> None:
        from stdev.vaes.flux_2_vae import Flux2VAE
        from stdev.vaes.minimax_h3_image_fast_encoder import BatchedTileH3Encoder
        from stdev.vaes.minimax_h3_image_vae import MiniMaxH3ImageVAE

        h3_vae = MiniMaxH3ImageVAE(str(H3_VAE_DIRECTORY), device=DEVICE, dtype=torch.bfloat16)
        self.h3_encoder = BatchedTileH3Encoder(h3_vae, use_bfloat16=True, compile_encoder=False)
        self.flux_vae = Flux2VAE(str(FLUX_VAE_DIRECTORY), device=DEVICE, dtype=torch.bfloat16)

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        args:
            image: [H, W, 3], channel_order: RGB, dtype: uint8, H and W multiples of 64
        returns:
            latents_h3: [1, 24, H / 16, W / 16], latents_flux2: [1, 32, H / 8, W / 8], hff: [1]
        """
        pixels = image.to(DEVICE).permute(2, 0, 1)[None].float() / 255.0
        return {
            "latents_h3": self.h3_encoder.encode(pixels).float(),
            "latents_flux2": self.flux_vae.encode(pixels)[:, :, 0].float(),
            "hff": estimate_immerkaer(pixels).float(),
        }


def build_model(variant: str, base_checkpoint: dict) -> tuple[H3TranslatorTransformer, dict, tuple[float, ...]]:
    """
    returns:
        model (float32, on DEVICE), model config dict, residual mean
    """
    pretrained_state = {name.replace("_orig_mod.", ""): tensor for name, tensor in base_checkpoint["model"].items()}
    residual_mean = tuple(base_checkpoint["residual_mean"])
    config = MODEL
    if variant == "mlp_base":
        statistics = torch.load(AR7_DIRECTORY / "bases" / "run_0003" / "statistics.pt")
        residual_mean = tuple(float(value) for value in statistics["residual_mean"])
        config = replace(
            MODEL,
            base_mlp_hidden=MLP_BASE_HIDDEN,
            residual_std=tuple(float(value) for value in statistics["residual_std"]),
        )
    model = H3TranslatorTransformer(config, residual_mean)
    model_state = model.state_dict()
    if variant == "random_init":
        for name in ("linear_base.weight", "linear_base.bias"):
            model_state[name] = pretrained_state[name]
    elif variant == "mlp_base":
        for name, tensor in pretrained_state.items():
            if not name.startswith(("linear_base", "residual_")):
                model_state[name] = tensor
        fit = torch.load(AR7_DIRECTORY / "bases" / "linear_translator" / "fit.pt")
        weight = fit["weight"]
        model_state["linear_base.weight"] = weight[:-1].T.reshape(model_state["linear_base.weight"].shape).contiguous()
        model_state["linear_base.bias"] = weight[-1].contiguous()
        for name, tensor in load_file(str(AR7_DIRECTORY / "run_0003" / "checkpoints" / "model.safetensors")).items():
            model_state["linear_base.network." + name.removeprefix("layers.")] = tensor
    else:
        model_state.update(pretrained_state)
    model.load_state_dict(model_state)
    if model.linear_base.network is not None:
        model.linear_base.network.requires_grad_(False)
    model.checkpointed_blocks = CHECKPOINTED_BLOCKS
    return model.to(DEVICE), asdict(config), residual_mean


def upload(local_path: Path, run_name: str) -> None:
    from stdev.storage.client import get_s3_client
    from stdev.storage.environment import load_env_file

    load_env_file(ENV_PATH)
    get_s3_client().upload_file(str(local_path), UPLOAD_BUCKET, f"{run_name}/{local_path.name}")
    print(f"uploaded {local_path.name} to s3://{UPLOAD_BUCKET}/{run_name}/", flush=True)


def main() -> None:
    arguments = parse_arguments()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = arguments.variant != "resolutions"
    run_directory = RUNS_DIRECTORY / arguments.run_name
    run_directory.mkdir(parents=True, exist_ok=True)
    base_checkpoint = torch.load(BASE_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model, model_config, residual_mean = build_model(arguments.variant, base_checkpoint)
    model.checkpointed_blocks = arguments.checkpointed_blocks
    del base_checkpoint
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    is_random_init = arguments.variant == "random_init"
    learning_rate = RANDOM_INIT_LEARNING_RATE if is_random_init else FINE_TUNE_LEARNING_RATE
    warmup_steps = RANDOM_INIT_WARMUP_STEPS if is_random_init else FINE_TUNE_WARMUP_STEPS
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=learning_rate, betas=ADAM_BETAS, weight_decay=WEIGHT_DECAY, fused=True
    )
    settings = {
        "variant": arguments.variant,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "minutes": arguments.minutes,
        "decay_fraction": DECAY_FRACTION,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable_parameters),
    }
    print(json.dumps(settings), flush=True)

    encoder = None
    if arguments.variant == "resolutions":
        loader = DataLoader(ResizedPhotos(), batch_size=None, num_workers=NUM_WORKERS, prefetch_factor=2)
        encoder = OnlineEncoder()
    else:
        loader = DataLoader(
            CachedPairs(), batch_size=CACHED_BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
        )
    batches = iter(loader)
    noise_generator = torch.Generator(device=DEVICE).manual_seed(SEED + 1)

    training_seconds = arguments.minutes * 60
    model.train()
    step = 0
    samples = 0
    loss_sum = 0.0
    log_lines = []
    start_time = time.perf_counter()
    while True:
        elapsed = time.perf_counter() - start_time
        if elapsed >= training_seconds:
            break
        decay_factor = min(1.0, (1.0 - elapsed / training_seconds) / DECAY_FRACTION)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * min(1.0, (step + 1) / warmup_steps) * decay_factor

        batch = next(batches)
        if encoder is not None:
            batch = encoder(batch)
        else:
            batch = {name: tensor.to(DEVICE, non_blocking=True) for name, tensor in batch.items()}
        latents_h3, latents_flux2, hff = batch["latents_h3"], batch["latents_flux2"], batch["hff"]
        batch_size = latents_h3.shape[0]
        if arguments.variant == "input_noise":
            noise_std = torch.rand(batch_size, device=DEVICE, generator=noise_generator) * INPUT_NOISE_MAX_STD
            noise_std = noise_std * (
                torch.rand(batch_size, device=DEVICE, generator=noise_generator) < INPUT_NOISE_PROBABILITY
            )
            latents_h3 = latents_h3 + noise_std[:, None, None, None] * torch.randn(
                latents_h3.shape, device=DEVICE, generator=noise_generator
            )
        with torch.no_grad():
            latents_base = model.linear_base(latents_h3)
        residual = model.to_residual(latents_flux2, latents_base)
        noise = torch.randn_like(residual)
        sigmas = shift_sigmas(torch.sigmoid(torch.randn(batch_size, device=DEVICE)), TRAINING_SIGMA_SHIFT)
        blend = sigmas[:, None, None, None]
        noisy_residual = (1.0 - blend) * residual + blend * noise
        hff_mask = torch.rand(batch_size, device=DEVICE) >= HFF_DROPOUT_PROBABILITY
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            velocity = model(noisy_residual, sigmas, latents_h3, latents_base, hff, hff_mask)
        loss = functional.mse_loss(velocity.float(), noise - residual)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters, GRADIENT_CLIP_NORM)
        optimizer.step()
        step += 1
        samples += batch_size
        loss_sum += loss.item()
        if step % LOG_INTERVAL_STEPS == 0:
            line = {
                "step": step,
                "samples": samples,
                "loss": loss_sum / LOG_INTERVAL_STEPS,
                "lr": optimizer.param_groups[0]["lr"],
                "minutes": (time.perf_counter() - start_time) / 60,
                "last_shape": list(latents_flux2.shape[-2:]),
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            print(json.dumps(line), flush=True)
            log_lines.append(line)
            loss_sum = 0.0

    parameters = [parameter.detach().cpu() for parameter in model.parameters()]
    checkpoint_path = run_directory / f"checkpoint_{step:09d}.pt"
    torch.save(
        {
            "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
            "ema": parameters,
            "state": {"step": step, "samples_seen": samples, "training_seconds": training_seconds},
            "model_config": model_config,
            "residual_mean": residual_mean,
            "architecture": "H3TranslatorTransformer",
            "finetune": {**settings, "base_checkpoint": BASE_CHECKPOINT_PATH.name},
        },
        checkpoint_path,
    )
    (run_directory / "training_log.json").write_text(json.dumps({"settings": settings, "log": log_lines}, indent=2))
    print(f"saved {checkpoint_path} after {step} steps / {samples} samples", flush=True)
    if not arguments.no_upload:
        upload(checkpoint_path, arguments.run_name)


if __name__ == "__main__":
    main()
