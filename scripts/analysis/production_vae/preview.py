"""Compare live RGBA previews at fixed Euler steps and on 1024² reconstruction codes."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from stdev.benchmark.profiling import measure_latency, measure_peak_memory
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, EXPORTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.vae.layers import TEST
from stdev.pipelines.vae.model import digest, verify_file
from stdev.pipelines.vae.selection import write_json
from stdev.training.run_paths import training_run_paths
from stdev.vaes.steppe_rgba_vae import SteppeRGBADecoder, SteppeRGBAVAE

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
import flow

STAGES = (1, 5, 12, 24)
PHOTOS = 64
BATCH = 4


def thumbnail(pixels: torch.Tensor, factor: int) -> torch.Tensor:
    """Straight [B,4,H,W] in [0,1] units to premultiplied [B,4,H/factor,W/factor] on a unit scale."""
    rgb, opacity = pixels.clamp(0, 1).split((3, 1), dim=1)
    premultiplied = torch.cat((rgb * opacity, opacity), dim=1)
    return functional.avg_pool2d(premultiplied, factor) if factor > 1 else premultiplied


def composite_delta(delta: torch.Tensor) -> torch.Tensor:
    """Premultiplied [B,4,H,W] error to signed [B,6,H,W] black and white composite errors."""
    return torch.cat((delta[:, :3], delta[:, :3] - delta[:, 3:]), dim=1)


def metrics(delta: torch.Tensor, previous: torch.Tensor | None = None) -> dict:
    """Premultiplied [B,4,H,W] errors on a unit scale to mean per-view PSNR and opacity error."""
    error = composite_delta(delta)
    per_view = error.view(len(delta), 2, -1).square().mean(2)
    result = dict(
        subjects=len(delta),
        composite_psnr=float(-10 * per_view.clamp_min(1e-12).log10().mean()),
        alpha_mae=float(delta[:, 3].abs().mean()),
    )
    if previous is not None:
        result["change_mae_bytes"] = float(composite_delta(delta - previous).abs().mean() * 255)
    return result


@torch.no_grad()
def trajectory(codec: SteppeRGBAVAE, probe: str) -> dict:
    """Replay the first 128 predictions and return raw [128,48,1,16,16] FP32 clean estimates."""
    source = training_run_paths(probe).benchmarks / "production_910"
    record = json.loads((source / "metrics.json").read_text())
    if record["weights"] != [
        codec.metadata["weights"][name]["sha256"] for name in ("rgb", "alpha")
    ]:
        raise ValueError("Preview probe has different encoders")
    if record["smoke"] or record["training"]["points"]["timed"]["seconds"] < 1800:
        raise ValueError("Expected a complete RGBA probe")
    folder = source / "timed"
    predictions = torch.load(folder / "predictions.pt", map_location="cuda", weights_only=True)
    model = flow.model_for(192, 910).eval()
    model.load_state_dict(torch.load(source / "timed.pt", map_location="cpu", weights_only=True))
    model.cuda()
    steps = 0
    values = {}

    def record_clean(
        module: nn.Module, inputs: tuple[torch.Tensor, ...], velocity: torch.Tensor
    ) -> None:
        """Recover the [128,64,192] clean token estimates from the actual Euler calls."""
        nonlocal steps
        steps += 1
        if steps in STAGES:
            state, sigma, _ = inputs
            clean = flow.unpack(state - velocity * sigma[:, None, None]).unsqueeze(2)
            values[steps] = clean * codec.scale + codec.center

    with model.register_forward_hook(record_clean):
        generated = flow.generate(model, predictions["labels"], seed=810)
    expected = generated.unsqueeze(2) * codec.scale + codec.center
    torch.testing.assert_close(expected[:, :, 0], predictions["latents"], atol=0, rtol=0)
    torch.testing.assert_close(values[24], expected[:128], atol=0, rtol=0)
    return dict(
        probe=probe,
        checkpoint=digest(source / "timed.pt"),
        predictions=digest(folder / "predictions.pt"),
        stages={
            step: dict(
                codes=raw.cpu(),
                pixels=torch.cat(
                    [thumbnail(codec.decode_raw(batch), 1).cpu() for batch in raw.split(64)]
                ),
            )
            for step, raw in values.items()
        },
    )


def image_batch(start: int) -> torch.Tensor:
    """Return [4,4,1024,1024] straight unit-scale pixels from 64 Axis photos or 64 native mosaics."""
    if start < PHOTOS:
        photos = np.load(
            BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r"
        )
        indices = np.linspace(0, 999, PHOTOS).round().astype(int)[start : start + BATCH]
        images = np.full((BATCH, 1024, 1024, 4), 255, dtype=np.uint8)
        images[..., :3] = photos[indices]
    else:
        layers = np.load(TEST / "rgba.npy", mmap_mode="r")
        indices = (start - PHOTOS) * 16 + np.arange(BATCH * 16)
        selected = layers[indices, indices % 2].reshape(BATCH, 4, 4, 256, 256, 4)
        images = selected.transpose(0, 1, 3, 2, 4, 5).reshape(BATCH, 1024, 1024, 4)
    return torch.from_numpy(images).permute(0, 3, 1, 2).cuda().float() / 255


@torch.no_grad()
def prepare(codec: SteppeRGBAVAE, root: Path, probe: str) -> None:
    """Save both the true 30-minute trajectory and fixed clean 1024² codes for every decoder."""
    record = trajectory(codec, probe)
    codes, reference = [], []
    for start in range(0, 2 * PHOTOS, BATCH):
        raw = codec.encode_raw(image_batch(start))
        codes.append(raw.bfloat16().cpu())
        reference.append(thumbnail(codec.decode_raw(raw), 4).cpu())
    record.update(codes=torch.cat(codes), reference=torch.cat(reference))
    path = root / "preview.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(record, temporary)
    temporary.replace(path)
    write_json(
        root / "preview.json",
        dict(
            sha256=digest(path),
            weights=codec.metadata["weights"],
            probe=probe,
            training_seed=910,
            sampling_seed=810,
            steps=24,
            stages=STAGES,
            replay_exact=True,
            predictions=record["predictions"],
            checkpoint=record["checkpoint"],
        ),
    )
    print("Verified 2,368 DiT predictions and 128 trajectory endpoints", flush=True)


@torch.no_grad()
def timing(decoder: SteppeRGBADecoder, codes: torch.Tensor) -> dict:
    """Profile one [1,48,1,h,w] raw code to a 4× reduced premultiplied RGBA8 preview in CPU RAM."""

    def transfer() -> torch.Tensor:
        """Return [1,2h,2w,4] premultiplied RGBA8 host pixels."""
        pixels = thumbnail(decoder.decode_raw(codes), 4).permute(0, 2, 3, 1)
        return pixels.mul(255).round().byte().contiguous().cpu()

    return dict(
        **measure_latency(transfer, 3, 12),
        peak_activation_mib=measure_peak_memory(transfer),
    )


@torch.no_grad()
def evaluate(codec: SteppeRGBAVAE, root: Path, probe: str) -> None:
    if codec.preset == "teacher":
        prepare(codec, root, probe)
        return
    parents = {key: codec.metadata["weights"][key] for key in ("rgb", "alpha")}
    teacher = (
        root.parent / f"steppe_rgba_teacher_{parents['rgb']['run']}_{parents['alpha']['run']}_bf16"
    )
    source = teacher / "preview.pt"
    metadata = json.loads((teacher / "preview.json").read_text())
    if metadata["weights"] != parents or metadata["probe"] != probe:
        raise ValueError("Incompatible teacher preview cache")
    verify_file(source, metadata["sha256"])
    cache = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    file = EXPORTS_DIRECTORY / (
        root.name.replace("steppe_rgba_", "steppe_rgba_decoder_", 1) + ".safetensors"
    )
    export = json.loads(file.with_suffix(".json").read_text())
    verify_file(file, export["sha256"])
    decoder = SteppeRGBADecoder(file)
    settings = json.loads((root / "settings.json").read_text())
    if decoder.metadata["bundle_sha256"] != settings["sha256"]:
        raise ValueError("Standalone decoder comes from a different bundle")
    raw = cache["codes"][:1].cuda().float()
    torch.testing.assert_close(codec.decode_raw(raw), decoder.decode_raw(raw), atol=0, rtol=0)
    normalized = (raw - codec.center) / codec.scale
    torch.testing.assert_close(codec.decode(normalized), decoder(normalized), atol=0, rtol=0)
    times = {"1024": timing(decoder, raw)}
    if codec.preset == "preview":
        times["4096"] = timing(decoder, raw.repeat(1, 1, 1, 4, 4))
    reduced = torch.cat(
        [
            thumbnail(decoder.decode_raw(batch.cuda().float()), 4).cpu()
            for batch in cache["codes"].split(BATCH)
        ]
    )
    difference = reduced - cache["reference"]
    stages, previous = {}, None
    for step in STAGES:
        target = cache["stages"][step]
        actual = torch.cat(
            [
                thumbnail(decoder.decode_raw(batch.cuda()), 1).cpu()
                for batch in target["codes"].split(64)
            ]
        )
        delta = actual - target["pixels"]
        stages[step] = metrics(delta, previous)
        previous = delta
    result = dict(
        reference=metadata["sha256"],
        file=file.name,
        sha256=export["sha256"],
        bytes=export["bytes"],
        parameters=export["parameters"],
        timing_ms=times,
        trajectory=stages,
        photos=metrics(difference[:PHOTOS]),
        mosaics=metrics(difference[PHOTOS:]),
    )
    write_json(root / "preview.json", result)
    print("Preview", result, flush=True)
