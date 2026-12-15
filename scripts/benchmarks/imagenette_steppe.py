"""Matched AR09-style residual Steppe 2× training and evaluation on Imagenette."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import ModuleType

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional

from stdev.paths import (
    BENCHMARK_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    MODELS_DIRECTORY,
    RESEARCH_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
from imagenette_dit import CACHE, SHARED, VAES, write_json
from imagenette_dit_eval import Evaluation, reference
from imagenette_steppe_cache import LOW, ORDER
from protocol import architecture

OUTPUT = BENCHMARK_OUTPUTS_DIRECTORY / "imagenette_steppe_128_256"
BATCH = 16
UPDATES = 32768
MAX_WIDTH = 128


def read_codes(root: Path, name: str, split: str) -> torch.Tensor:
    """Load normalized FP32 CUDA [N,C,H,W] codes in the HR manifest's order."""
    manifest = json.loads((CACHE / "manifest.json").read_text())["splits"][split]
    local = json.loads((root / "manifest.json").read_text())["splits"][split]
    data = load_file(root / name / f"{split}.safetensors")
    assert local["paths"] == manifest["paths"] and data["labels"].tolist() == manifest["labels"]
    codes = data["latents"].cuda()
    assert len(codes) == len(manifest["labels"]) and torch.isfinite(codes).all()
    return codes


def setup_model(module: ModuleType, width: int, patch: int) -> nn.Module:
    """Keep the same AR09 seed and copy every shape-compatible parameter across widths."""
    module.LATENT_CHANNELS = 32
    torch.manual_seed(module.SEED)
    original = module.build_model().state_dict()
    module.LATENT_CHANNELS = width
    torch.manual_seed(module.SEED)
    model = module.build_model()
    current = model.state_dict()
    for key, value in original.items():
        if current[key].shape == value.shape:
            current[key].copy_(value)
    native_align = module.align_source

    def align(source: torch.Tensor) -> torch.Tensor:
        """Packed [B,D,8,8] to [B,D,16,16] with interpolation on the native lattice."""
        return functional.pixel_unshuffle(
            native_align(functional.pixel_shuffle(source, patch)), patch
        )

    module.align_source = align
    return model


def fingerprint(model: nn.Module, shared: bool = False) -> str:
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        if shared and key in (
            "input_conv.weight",
            "source_encoder.input_conv.weight",
            "output.weight",
            "output.bias",
        ):
            continue
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def pairs(name: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Normalized [N,D,8,8] source and [N,D,16,16] residual with native channel statistics."""
    high = read_codes(CACHE, name, "train")
    low = read_codes(LOW, name, "train")
    patch = high.shape[-1] // 16
    assert patch in (1, 2) and low.shape[-2:] == (8 * patch, 8 * patch)
    spread, center = torch.std_mean(high, dim=(0, 2, 3), correction=0, keepdim=True)
    residual = high - functional.interpolate(
        low, scale_factor=2, mode="bilinear", align_corners=False
    )
    scale = residual.std(dim=(0, 2, 3), correction=0, keepdim=True)
    assert spread.min() > 0 and scale.min() > 0
    source = functional.pixel_unshuffle((low - center) / spread, patch)
    target = functional.pixel_unshuffle(residual / scale, patch)
    stats = dict(
        patch=patch,
        width=source.shape[1],
        center=center.flatten().tolist(),
        spread=spread.flatten().tolist(),
        scale=scale.flatten().tolist(),
    )
    return source, target, stats


def train(name: str, directory: Path, updates: int) -> dict:
    source, target, stats = pairs(name)
    module, _ = architecture()
    model = setup_model(module, stats["width"], stats["patch"])
    record = dict(
        vae=name,
        updates=updates,
        batch=BATCH,
        statistics=stats,
        seed=module.SEED,
        parameters=sum(p.numel() for p in model.parameters()),
        initial=fingerprint(model),
        shared=fingerprint(model, True),
    )
    print(name, record["parameters"], record["shared"], flush=True)
    model.cuda().train()
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=rate,
        betas=module.ADAM_BETAS,
        weight_decay=module.WEIGHT_DECAY,
        fused=True,
        capturable=True,
    )

    def step() -> torch.Tensor:
        """One update to [loss, gradient norm, batch indices, sigmas, noise samples]."""
        optimizer.zero_grad(set_to_none=True)
        indices = torch.randint(len(source), (BATCH,), device="cuda")
        low = source.index_select(0, indices)
        clean = target.index_select(0, indices)
        noise = torch.randn(BATCH, MAX_WIDTH, 16, 16, device="cuda")[:, : stats["width"]]
        sigma = module.sample_training_sigmas(BATCH, "cuda")
        state = clean.lerp(noise, sigma[:, None, None, None])
        with torch.autocast("cuda", dtype=module.TRAINING_DTYPE, cache_enabled=False):
            prediction = model(state, sigma, low)
        loss = functional.mse_loss(prediction.float(), noise - clean)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), module.GRADIENT_CLIP_NORM)
        optimizer.step()
        return torch.cat(
            [loss.detach().view(1), norm.view(1), indices.float(), sigma, noise[:, 0, 0, 0]]
        )

    torch.cuda.manual_seed(module.SEED)
    for _ in range(5):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        metrics = step()
    graph.replay()
    first = metrics.clone()
    graph.replay()
    assert not torch.equal(first[2:], metrics[2:])
    for state in optimizer.state.values():
        for tensor in state.values():
            tensor.zero_()
    assert record["initial"] == fingerprint(model)
    controls = torch.empty((updates, len(metrics)), device="cuda")
    history = []
    torch.cuda.synchronize()
    started = time.monotonic()
    for index in range(updates):
        warmup = min(1.0, (index + 1) / module.WARMUP_STEPS)
        decay = min(1.0, (1 - index / updates) / module.DECAY_FRACTION)
        rate.fill_(module.LEARNING_RATE * warmup * decay)
        graph.replay()
        controls[index].copy_(metrics)
        if (index + 1) % 256 == 0 or index + 1 == updates:
            recent = controls[(index // 256) * 256 : index + 1]
            loss, norm = float(recent[:, 0].mean()), float(recent[:, 1].max())
            if not math.isfinite(loss + norm):
                raise FloatingPointError((name, index, loss, norm))
            seconds = time.monotonic() - started
            history.append(dict(step=index + 1, loss=loss, norm=norm, seconds=seconds))
            print(name, history[-1], flush=True)
            if (directory / "control" / "stop").exists():
                raise SystemExit("Stopped by control file")
    assert all(int(state["step"]) == updates for state in optimizer.state.values())
    record.update(
        seconds=seconds,
        history=history,
        draws=hashlib.sha256(controls[:, 2:].cpu().contiguous().numpy()).hexdigest(),
    )
    save_file(model.state_dict(), directory / "model.safetensors")
    write_json(directory / "train.json", record)
    return record


@torch.inference_mode()
def sample(directory: Path, record: dict, smoke: bool) -> torch.Tensor:
    """Raw Steppe sampled HR wrapper codes [N,C,H,W] for the ordered validation set."""
    stats = record["statistics"]
    patch, width = stats["patch"], stats["width"]
    module, _ = architecture()
    model = setup_model(module, width, patch)
    model.load_state_dict(load_file(directory / "model.safetensors"))
    model.to("cuda", module.INFERENCE_DTYPE).eval()
    center, spread, scale = (
        torch.tensor(stats[key], device="cuda").view(1, -1, 1, 1)
        for key in ("center", "spread", "scale")
    )
    low = read_codes(LOW, record["vae"], "val")
    if smoke:
        low = low[:32]
    batches = 64
    source = torch.zeros((batches, width, 8, 8), device="cuda", dtype=module.INFERENCE_DTYPE)
    noisy = torch.zeros((batches, width, 16, 16), device="cuda", dtype=module.INFERENCE_DTYPE)
    time_input = torch.ones(batches, device="cuda")
    for _ in range(3):
        model(noisy, time_input, source)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        velocity = model(noisy, time_input, source)
    generator = torch.Generator(device="cuda").manual_seed(module.INFERENCE_SEED)
    initial = torch.randn(8, MAX_WIDTH, 16, 16, generator=generator, device="cuda")[
        :, :width
    ].repeat(batches // 8, 1, 1, 1)
    schedule = module.shift_sigmas(
        torch.linspace(1.0, 0.0, module.NUM_SAMPLING_STEPS + 1, device="cuda"),
        module.SAMPLING_SIGMA_SHIFT,
    )
    outputs = []
    for batch in low.split(batches):
        source[: len(batch)].copy_(functional.pixel_unshuffle((batch - center) / spread, patch))
        state = initial
        for sigma, delta in zip(schedule[:-1], schedule.diff(), strict=True):
            time_input.copy_(sigma)
            noisy.copy_(state)
            graph.replay()
            state = state + delta * velocity.float()
        base = functional.interpolate(batch, scale_factor=2, mode="bilinear", align_corners=False)
        outputs.append(base + scale * functional.pixel_shuffle(state[: len(batch)], patch))
    result = torch.cat(outputs)
    assert result.isfinite().all()
    return result


def check_matches(root: Path, record: dict) -> None:
    for path in root.glob("*/train.json"):
        other = json.loads(path.read_text())
        keys = ["updates", "shared", "draws", "batch"]
        if other["statistics"]["width"] == record["statistics"]["width"]:
            keys.append("initial")
        for key in keys:
            assert record[key] == other[key], (key, path)


def run(name: str, smoke: bool) -> None:
    root = DEV_DIRECTORY / "imagenette_steppe" if smoke else OUTPUT
    encoder = SHARED.get(name, name)
    directory = root / encoder
    (directory / "control").mkdir(parents=True, exist_ok=True)
    output = root / name
    output.mkdir(exist_ok=True)
    if name != encoder:
        for split in ("train", "val"):
            for folder in (CACHE, LOW):
                assert torch.equal(
                    read_codes(folder, name, split), read_codes(folder, encoder, split)
                )
    updates = 128 if smoke else UPDATES
    if not (directory / "train.json").exists():
        record = train(encoder, directory, updates)
    else:
        record = json.loads((directory / "train.json").read_text())
    assert record["updates"] == updates and record["vae"] == encoder
    check_matches(root, record)
    path = directory / "upscaled.safetensors"
    if not path.exists():
        codes = sample(directory, record, smoke)
        save_file(dict(latents=codes), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    else:
        codes = load_file(path, device="cuda")["latents"]
    torch.cuda.empty_cache()
    reference()
    labels = torch.tensor(
        json.loads((CACHE / "manifest.json").read_text())["splits"]["val"]["labels"], device="cuda"
    )
    assert len(codes) == (32 if smoke else len(labels))
    evaluator = Evaluation()
    scores = evaluator.score(
        name, VAES[name].load().eval(), codes, labels[: len(codes)], output, "upscaled"
    )
    scores.update(vae=name, encoder=encoder, seconds=record["seconds"], updates=record["updates"])
    write_json(output / "metrics.json", scores)
    print(json.dumps(scores), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=ORDER)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.name, args.smoke)


if __name__ == "__main__":
    main()
