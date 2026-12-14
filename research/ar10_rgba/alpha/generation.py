"""Short AR10 DiT controls for a zero opaque code with training-only scale calibration."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from codec import RGBVAE, load_alpha

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from probe import (
    DATASET,
    SECONDS,
    UPDATES,
    Probe,
    decode,
    encode,
    evaluate,
    evaluate_layers,
    evaluation_reference,
    extract,
    identity,
    network,
    pack,
    source,
    write_json,
)

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "opaque_zero" / "generation"
DEV = DEV_DIRECTORY / "ar10_rgba"


class Separate(nn.Module):
    """Provide the benchmark's joint tensor interface using two separate frozen codecs."""

    separate = True

    def __init__(self, name: str, calibration: str, replicate: bool) -> None:
        super().__init__()
        self.rgb = RGBVAE().to("cuda", memory_format=torch.channels_last, dtype=torch.bfloat16)
        self.alpha = load_alpha(name, "cuda", torch.bfloat16, calibration)
        if replicate:
            self.alpha.replicate_edges()
        self.latent_channels = 32 + self.alpha.latent_channels

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Straight unit [B,4,H,W] layers to raw FP32 [B,32+K,1,H/8,W/8] codes."""
        color = self.rgb.encode(x[:, :3])
        opacity = self.alpha.encode(x[:, 3:])
        return torch.cat((color, opacity), 1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw [B,32+K,1,h,w] codes to straight FP32 [B,4,H,W] in unit scale."""
        return torch.cat((self.rgb.decode(codes[:, :32]), self.alpha.decode(codes[:, 32:])), 1)


@torch.no_grad()
def training_data(model: Separate, scale_mode: str, smoke: bool) -> tuple[dict, dict]:
    start = time.monotonic()
    training = TRAINING_DATA_DIRECTORY / DATASET
    test = BENCHMARK_DATA_DIRECTORY / DATASET
    images, labels = source(training, smoke)
    validation, classes = source(test, smoke)
    raw = encode(model, images, model.latent_channels)
    scale, center = torch.std_mean(raw, (0, 2, 3), keepdim=True)
    if scale_mode == "rms":
        scale[:, 32:] = raw[:, 32:].square().mean((0, 2, 3), keepdim=True).sqrt()
    if scale_mode != "center":
        center[:, 32:] = 0
    assert scale.isfinite().all() and scale.min() > 1e-6
    tokens = pack((raw - center) / scale).bfloat16()
    opaque = (-center[:, 32:] / scale[:, 32:]).flatten()
    if scale_mode != "center":
        assert not bool(opaque.count_nonzero())
    del raw
    valid = encode(model, validation, model.latent_channels)
    packed = pack((valid - center) / scale).bfloat16()
    metadata = dict(
        channels=model.latent_channels,
        train_sha256=identity(training / "manifest.json"),
        test_sha256=identity(test / "manifest.json"),
        train=len(labels),
        test=len(classes),
        center=center.flatten().tolist(),
        scale=scale.flatten().tolist(),
        opaque_rms=float(opaque.square().mean().sqrt()),
        prepare_seconds=time.monotonic() - start,
    )
    print(
        "prepared",
        metadata["channels"],
        metadata["train"],
        "opaque RMS",
        metadata["opaque_rms"],
        flush=True,
    )
    return dict(
        raw_validation=valid,
        training=tokens,
        validation=packed,
        labels=labels,
        classes=classes,
        center=center,
        scale=scale,
        fixed=None,
    ), metadata


def measure(
    name: str, scale: str, calibration: str, replicate: bool, seed: int, smoke: bool
) -> None:
    vae = Separate(name, calibration, replicate).eval().requires_grad_(False)
    suffix = f"{name}-{calibration}-{scale}" + ("-replicate" if replicate else "")
    base = DEV / "smoke_zero_generation" if smoke else OUT
    folder = base / str(seed) / suffix
    folder.mkdir(exist_ok=True, parents=True)
    final = folder / "metrics.json"
    settings = dict(
        vae=name,
        weights=vae.alpha.weights,
        task="layers",
        seed=seed,
        scale=scale,
        calibration=calibration,
        replicate=replicate,
        smoke=smoke,
        hff=None,
        posterior="mean",
        dtype="bf16",
    )
    if final.exists() and not smoke:
        assert json.loads(final.read_text())["settings"] == settings
        return
    data, meta = training_data(vae, scale, smoke)
    real = None if smoke else evaluation_reference(BENCHMARK_DATA_DIRECTORY / DATASET)
    raw = data.pop("raw_validation")
    result = dict(settings=settings, data=meta)
    if not smoke:
        pixels = decode(vae, raw, None)
        result["reconstruction"] = evaluate_layers(
            real, extract(pixels, data["classes"], network("cuda"))
        )
        del pixels
    del raw
    torch.cuda.empty_cache()
    learner = Probe(data.pop("training"), data.pop("labels"), seed)
    result["training"] = learner.run(folder, smoke, UPDATES, SECONDS)
    del learner
    torch.cuda.empty_cache()
    plots = folder / "plots" if smoke else DEV / "images" / "opaque_zero" / str(seed)
    plots.mkdir(exist_ok=True, parents=True)
    evaluated = {}
    result["results"] = {}
    for key in ("matched", "timed"):
        point = result["training"]["points"][key]
        checkpoint = folder / point["ema_file"]
        if checkpoint not in evaluated:
            evaluated[checkpoint] = evaluate(
                data, meta, vae, "layers", folder, plots, suffix, key, checkpoint, seed, smoke, real
            )
        result["results"][key] = evaluated[checkpoint]
    write_json(final, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("scale", choices=["center", "std", "rms"])
    parser.add_argument("--calibration", choices=["white", "both", "taper"], default="white")
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        measure(args.name, args.scale, args.calibration, args.replicate, args.seed, args.smoke)


if __name__ == "__main__":
    main()
