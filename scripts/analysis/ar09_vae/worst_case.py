"""Find high-error 8-bit image roundtrips for frozen VAEs by projected gradient ascent."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_CACHE_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import decode, encode, model_for

BASE = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "worst_case"
MODELS = ("flux2", "kvae", "0074", "0093", "0075", "0082", "0089", "0022", "0031", "qwen")
LABELS = {"flux2": "FLUX.2", "kvae": "KVAE 3.0", "qwen": "QI 2.1"}
FREE = ("uniform", "smooth", "natural")
PHOTOS = ("portrait", "circuit")
TASKS = (*FREE, "repeat8", *PHOTOS)
SEED = 7251
LIMIT = 8


def load(name: str, device: str) -> nn.Module:
    """Load fp32 weights without constructing derivatives for the model parameters."""
    model = model_for(name, "cpu").eval().requires_grad_(False)
    if name in {"flux2", "kvae"}:
        model.model.to(memory_format=torch.channels_last)
    assert not hasattr(model, "sampler")
    assert all(not parameter.requires_grad for parameter in model.parameters())
    return model.to(device)


def roundtrip(model: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Floating RGB [B,3,H,W] in [0,1] to clipped posterior-mean reconstruction of the same shape."""
    if hasattr(model, "posterior"):
        means = model.posterior(image * 2 - 1)[0]
        result = (model.reconstruct(means) + 1) * 0.5
    else:
        source = image
        if model.pixel_channels == 4:
            source = torch.cat((image, torch.ones_like(image[:, :1])), 1)
        means = model._encode(source.unsqueeze(2))
        result = model._decode(means)[:, :3, 0]
    assert image.shape == result.shape
    return result.clamp(0, 1)


def quantize(image: torch.Tensor) -> torch.Tensor:
    """Floating RGB [B,3,H,W] in [0,1] to byte-grid values with a straight-through derivative."""
    rounded = image.mul(255).round().div(255)
    return rounded.detach() + (image - image.detach())


def as_bytes(image: torch.Tensor) -> torch.Tensor:
    """Floating RGB [B,3,H,W] in [0,1] to uint8 [B,3,H,W]."""
    return image.detach().clamp(0, 1).mul(255).round().byte()


def store_image(path: Path, data: torch.Tensor) -> None:
    """Write and verify one uint8 RGB [3,H,W] image."""
    assert data.dtype == torch.uint8 and data.shape[0] == 3
    pixels = data.detach().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)
    with Image.open(path) as restored:
        assert np.array_equal(np.asarray(restored), pixels)


def read_image(path: Path) -> torch.Tensor:
    """Read one 8-bit RGB PNG as uint8 [3,H,W]."""
    with Image.open(path) as image:
        assert image.mode == "RGB"
        return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)


def stimuli(size: int) -> dict[str, torch.Tensor]:
    """Deterministic CPU float32 RGB images [3,S,S] in [0,1] for probes and initial points."""
    assert size % 16 == 0 and 64 <= size <= 256
    generator = torch.Generator().manual_seed(SEED)

    def random(side: int) -> torch.Tensor:
        """Independent uniform RGB [3,side,side] in [0,1]."""
        return torch.rand(3, side, side, generator=generator)

    cache = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")

    def crop(index: int, left: int, top: int) -> torch.Tensor:
        """Axis RGB [3,S,S], in [0,1], centered in a preselected 256² crop."""
        y = top + (256 - size) // 2
        x = left + (256 - size) // 2
        return (
            torch.from_numpy(cache[index, y : y + size, x : x + size].copy())
            .permute(2, 0, 1)
            .float()
            / 255
        )

    portrait = crop(350, 254, 97)
    circuit = crop(841, 374, 32)
    tile = random(8).repeat(1, size // 8, size // 8)
    smooth = functional.interpolate(
        random(size // 16)[None], size=(size, size), mode="bilinear", align_corners=False
    )[0]
    result = dict(
        uniform=random(size),
        smooth=smooth,
        natural=portrait,
        repeat8=tile,
        binary=random(size).round(),
        clean_portrait=portrait,
        clean_circuit=circuit,
    )
    for key in PHOTOS:
        result[key] = (result[f"clean_{key}"] + (random(size) * 2 - 1) * (LIMIT / 255)).clamp(0, 1)
    return {key: quantize(value) for key, value in result.items()}


def image_score(image: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
    """RGB [B,3,H,W] in [0,1] to one full-frame mean square error per example."""
    return (reconstructed - image).square().mean((1, 2, 3))


def validate(model: nn.Module, inputs: torch.Tensor) -> None:
    """Check graph connectivity and equivalence to the public evaluator on RGB [B,3,S,S] in [0,1]."""
    x = inputs[:1].clone().requires_grad_(True)
    y = roundtrip(model, x)
    with torch.no_grad():
        public = decode(model, encode(model, x))
        torch.testing.assert_close(y, public, rtol=2e-5, atol=2e-6)
    through_model = torch.autograd.grad(y.square().mean(), x)[0]
    assert through_model.isfinite().all() and through_model.abs().max() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def optimize(
    model: nn.Module,
    inputs: dict[str, torch.Tensor],
    tasks: tuple[str, ...],
    steps: int,
    photo_limits: dict[str, int] | None = None,
) -> tuple[dict, dict]:
    """Maximize full-image MSE for independent [3,S,S] RGB inputs in [0,1] under box constraints."""
    if photo_limits is None:
        photo_limits = dict.fromkeys(PHOTOS, LIMIT)
    device = next(model.parameters()).device
    initial = torch.stack([inputs[key] for key in tasks]).to(
        device=device, memory_format=torch.channels_last
    )
    low = torch.zeros_like(initial)
    high = torch.ones_like(initial)
    rates = initial.new_full((len(tasks), 1, 1, 1), 0.065)
    periodic = torch.tensor([key == "repeat8" for key in tasks], device=device).view(-1, 1, 1, 1)
    for index, key in enumerate(tasks):
        if key in photo_limits:
            source = inputs[f"clean_{key}"].to(device)
            limit = photo_limits[key] / 255
            low[index] = (source - limit).clamp_min(0)
            high[index] = (source + limit).clamp_max(1)
            rates[index] = limit / 4
    current = initial.clone().requires_grad_(True)
    first = torch.zeros_like(current)
    second = torch.zeros_like(current)
    best = current.detach().clone()
    best_output = torch.zeros_like(current)
    best_score = initial.new_full((len(tasks),), -1.0)
    best_step = torch.zeros(len(tasks), device=device, dtype=torch.long)
    traces = []
    size = current.shape[-1]
    for step in range(steps + 1):
        image = quantize(current)
        output = quantize(roundtrip(model, image))
        error = image_score(image, output)
        traces.append(error.detach())
        with torch.no_grad():
            improved = error > best_score
            best_score = torch.maximum(best_score, error)
            best_step.masked_fill_(improved, step)
            mask = improved[:, None, None, None]
            best.copy_(torch.where(mask, image, best))
            best_output.copy_(torch.where(mask, output, best_output))
        if step == steps:
            break
        gradient = torch.autograd.grad(error.sum(), current)[0]
        with torch.no_grad():
            if "repeat8" in tasks:
                cells = gradient.reshape(len(tasks), 3, size // 8, 8, size // 8, 8)
                shared = cells.mean((2, 4), keepdim=True)
                gradient = torch.where(
                    periodic, shared.expand_as(cells).reshape_as(gradient), gradient
                )
            first.lerp_(gradient, 0.1)
            second.mul_(0.99).addcmul_(gradient, gradient, value=0.01)
            correction = math.sqrt(1 - 0.99 ** (step + 1)) / (1 - 0.9 ** (step + 1))
            schedule = 0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * step / steps))
            increment = first / (second.sqrt() + 1e-12)
            current.addcmul_(rates, increment, value=correction * schedule).clamp_(
                min=low, max=high
            )
        if step in (0, 15, 63) or (step + 1) % 128 == 0:
            print("ascent", tasks, step, [round(v, 5) for v in best_score.tolist()], flush=True)
    trace = torch.stack(traces).cpu()
    assert trace.isfinite().all() and trace.min() >= 0 and trace.max() <= 1
    torch.testing.assert_close(best_score.cpu(), trace.max(0).values)
    returned = {}
    summary = {}
    for index, key in enumerate(tasks):
        x = as_bytes(best[index]).cpu()
        y = as_bytes(best_output[index]).cpu()
        if key in photo_limits:
            assert (
                x.short() - as_bytes(inputs[f"clean_{key}"]).short()
            ).abs().max() <= photo_limits[key]
        if key == "repeat8":
            assert torch.equal(x, x[:, :8, :8].repeat(1, size // 8, size // 8))
        measured = (x.double() - y.double()).square().mean().item() / 255**2
        assert abs(measured - float(best_score[index])) < 2e-7
        returned[key] = (x, y)
        summary[key] = dict(
            mse=measured, step=int(best_step[index]), trace=trace[:, index].tolist()
        )
    return returned, summary


def search(name: str, device: str, size: int, steps: int, batch: int, tag: str) -> None:
    directory = BASE / tag / "sources" / name
    directory.mkdir(parents=True, exist_ok=True)
    model = load(name, device)
    inputs = stimuli(size)
    validate(model, inputs["uniform"][None].to(device=device, memory_format=torch.channels_last))
    start = time.monotonic()
    summaries = {}
    for offset in range(0, len(TASKS), batch):
        pictures, record = optimize(model, inputs, TASKS[offset : offset + batch], steps)
        summaries.update(record)
        for key, (source, result) in pictures.items():
            store_image(directory / f"{key}.png", source)
            store_image(directory / f"{key}_output.png", result)
    key = max(FREE, key=lambda mode: summaries[mode]["mse"])
    hashes = {
        mode: hashlib.sha256(as_bytes(value).contiguous().numpy().tobytes()).hexdigest()
        for mode, value in inputs.items()
    }
    row = dict(
        model=name,
        device=device,
        steps=steps,
        size=size,
        seed=SEED,
        batch=batch,
        limit=LIMIT,
        initial_hashes=hashes,
        seconds=time.monotonic() - start,
        free=key,
        results=summaries,
    )
    if device == "cuda":
        row["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (directory / "scores.json").write_text(json.dumps(row, indent=2, allow_nan=False))
    print(
        name,
        key,
        round(row["seconds"], 2),
        *(f"{mode}={record['mse']:.6f}" for mode, record in summaries.items()),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tag", default="rgb256")
    options = parser.parse_args()
    assert options.tag.replace("_", "").isalnum() and options.steps > 0 and options.batch > 0
    for name in options.models:
        if options.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        search(name, options.device, options.size, options.steps, options.batch, options.tag)


if __name__ == "__main__":
    main()
