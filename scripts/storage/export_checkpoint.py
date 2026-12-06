"""
Downloads the newest checkpoint of one or more runs (pretraining, distillation, small students) from the
checkpoints bucket and converts each to a ComfyUI ready safetensors file (EMA or raw weights plus model config
and architecture metadata).

Persistent buffers (H3 translator: linear base, residual statistics) are stored next to the weights.

Usage: python scripts/storage/export_checkpoint.py [--run wan_pretrain_v1 wan_distill_v1 wan_small_s20m flux_pretrain_v1
       h3_translator_v1 h3_distill_v1 ...] [--weights ema|raw] [--output-dir DIR]
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from stdev.paths import EXPORTS_DIRECTORY
from stdev.pipelines.flux2.model import FluxUpscalerTransformer
from stdev.pipelines.flux2.model import ModelConfig as FluxModelConfig
from stdev.pipelines.h3_translator.distill.student import H3StudentTransformer
from stdev.pipelines.h3_translator.model import H3TranslatorTransformer
from stdev.pipelines.wan2_1.distill.student import WanStudentTransformer
from stdev.pipelines.wan2_1.model import ModelConfig as WanModelConfig
from stdev.pipelines.wan2_1.model import WanUpscalerTransformer
from stdev.storage.client import get_s3_client

BUCKET_NAME = "checkpoints"
DEFAULT_OUTPUT_DIRECTORY = EXPORTS_DIRECTORY
VAE_BY_RUN_PREFIX = {"wan_": "wan_2_1", "flux_": "flux_2", "h3_video_": "h3_video", "h3_": "h3_image"}
DEFAULT_ARCHITECTURE_BY_VAE = {
    "wan_2_1": "WanUpscalerTransformer",
    "flux_2": "FluxUpscalerTransformer",
    "h3_image": "H3TranslatorTransformer",
    "h3_video": "H3VideoUpscalerTransformer",
}
ARCHITECTURES = {
    "WanUpscalerTransformer": (WanUpscalerTransformer, WanModelConfig),
    "WanStudentTransformer": (WanStudentTransformer, WanModelConfig),
    "FluxUpscalerTransformer": (FluxUpscalerTransformer, FluxModelConfig),
    "H3TranslatorTransformer": (H3TranslatorTransformer, FluxModelConfig),
    "H3StudentTransformer": (H3StudentTransformer, FluxModelConfig),
}
H3_ARCHITECTURES = ("H3TranslatorTransformer", "H3StudentTransformer")
COMPILED_PREFIX = "_orig_mod."


def build_model(architecture: str, model_config: dict, checkpoint: dict) -> torch.nn.Module:
    if architecture in ("H3VideoUpscalerTransformer", "H3VideoStudentTransformer", "H3VideoMultistepStudentTransformer"):
        from stdev.pipelines.h3_video.distill.student import (
            H3VideoMultistepStudentTransformer,
            H3VideoStudentTransformer,
        )
        from stdev.pipelines.h3_video.model import H3VideoUpscalerTransformer, ModelConfig
        from stdev.pipelines.h3_video.pretrain.config import RESIDUAL_MEAN, RESIDUAL_STD

        config = ModelConfig(**model_config)
        if architecture == "H3VideoMultistepStudentTransformer":
            return H3VideoMultistepStudentTransformer(config)
        if architecture == "H3VideoStudentTransformer":
            return H3VideoStudentTransformer(config)
        return H3VideoUpscalerTransformer(config, RESIDUAL_MEAN, RESIDUAL_STD)
    model_class, config_class = ARCHITECTURES[architecture]
    if architecture in H3_ARCHITECTURES:
        config = config_class(**{**model_config, "residual_std": tuple(model_config["residual_std"])})
        return model_class(config, tuple(checkpoint["residual_mean"]))
    return model_class(config_class(**model_config))


def find_latest_key(client, run: str) -> str:
    listed = client.list_objects_v2(Bucket=BUCKET_NAME, Prefix=f"{run}/").get("Contents", [])
    keys = sorted(item["Key"] for item in listed if item["Key"].endswith(".pt"))
    if not keys:
        raise FileNotFoundError(f"no checkpoints under s3://{BUCKET_NAME}/{run}/")
    return keys[-1]


def convert(checkpoint_path: Path, weights: str, vae_name: str, run: str, output_directory: Path) -> Path:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = dict(checkpoint["model_config"])
    architecture = checkpoint.get("architecture", DEFAULT_ARCHITECTURE_BY_VAE[vae_name])
    step = checkpoint["state"]["step"]
    raw_state = {name.replace(COMPILED_PREFIX, ""): tensor for name, tensor in checkpoint["model"].items()}
    if weights == "ema":
        model = build_model(architecture, model_config, checkpoint)
        names = [name for name, _ in model.named_parameters()]
        tensors = {name: tensor.float().contiguous() for name, tensor in zip(names, checkpoint["ema"], strict=True)}
        for name, _ in model.named_buffers():
            if name in raw_state:
                tensors[name] = raw_state[name].float().contiguous()
    else:
        tensors = {name: tensor.float().contiguous() for name, tensor in raw_state.items()}
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / f"{vae_name}_{run}_{weights}_step{step:09d}.safetensors"
    metadata = {
        "vae": vae_name,
        "architecture": architecture,
        "model_config": json.dumps(model_config),
        "run": run,
        "weights": weights,
        "step": str(step),
    }
    save_file(tensors, str(output_path), metadata=metadata)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", default=["wan_pretrain_v1"])
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    arguments = parser.parse_args()

    client = get_s3_client()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for run in arguments.run:
        vae_name = next(vae for prefix, vae in VAE_BY_RUN_PREFIX.items() if run.startswith(prefix))
        key = find_latest_key(client, run)
        checkpoint_path = arguments.output_dir / Path(key).name
        client.download_file(BUCKET_NAME, key, str(checkpoint_path))
        output_path = convert(checkpoint_path, arguments.weights, vae_name, run, arguments.output_dir)
        checkpoint_path.unlink()
        print(f"saved {output_path}")


if __name__ == "__main__":
    main()
