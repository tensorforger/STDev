"""Audit live x0 previews at multiple points in the existing 0133 conditional sampler."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from stdev.benchmark.profiling import measure_latency, measure_peak_memory
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import get_vae, write_json
from distill_eval import BASE, EXPERIMENT, ROOT, verify
from protocol import architecture, scales, set_residual_scale
from response_controls import digest, read
from seams import gradient_profile
from steppe_codes import checkpoint, codes

CACHE = BENCHMARK_CACHE_DIRECTORY / "ar09_distill_preview"
STAGES = (1, 5, 15, 30)
BATCH = 8
ROWS = 64
ACTUAL = ROOT / "preview"


def positions() -> list[int]:
    """Use complete eight-image batches so that all final predictions reproduce exactly."""
    return [
        int(i * BATCH + j)
        for i in np.linspace(0, 124, ROWS // BATCH).round().astype(int)
        for j in range(BATCH)
    ]


def bytes_rgb(model: torch.nn.Module, z: torch.Tensor) -> torch.Tensor:
    """Raw [B,32,128,128] to clipped [B,1024,1024,3] RGB bytes in the original batch size."""
    assert z.shape == (BATCH, 32, 128, 128)
    images = torch.cat(
        [model.decode(chunk.unsqueeze(2)).float().clamp(0, 1) for chunk in z.split(4)]
    )
    assert images.isfinite().all()
    return images.mul(255).round().byte().permute(0, 2, 3, 1).contiguous()


@torch.no_grad()
def cache(smoke: bool) -> None:
    """Save held-out clean estimates x_t − t v_t before Euler updates and verify the last step."""
    path, settings = checkpoint(EXPERIMENT)
    stats = EXPERIMENT.statistics()
    module, _ = architecture()
    set_residual_scale(module, stats)
    center, spread, _ = scales(stats, "cuda")
    model = module.build_model()
    model.load_state_dict(load_file(path))
    model.to("cuda", module.INFERENCE_DTYPE).eval().requires_grad_(False)
    reference = codes(EXPERIMENT)
    teacher = get_vae(BASE).eval().requires_grad_(False)
    _, condition = EXPERIMENT.maps(True)
    rows = positions()
    sigmas = module.shift_sigmas(
        torch.linspace(1.0, 0.0, 31, device="cuda"), module.SAMPLING_SIGMA_SHIFT
    )
    records = {stage: [] for stage in STAGES}
    preview = {stage: [] for stage in STAGES}
    for b in range(0, BATCH if smoke else ROWS, BATCH):
        indices = rows[b : b + BATCH]
        x = (torch.from_numpy(condition[indices]).cuda().float() - center) / spread
        generator = torch.Generator(device="cuda").manual_seed(module.INFERENCE_SEED)
        state = module.INITIAL_NOISE_SCALE * torch.randn(
            (len(x), 32, 128, 128), generator=generator, device="cuda"
        )
        source = x.to(module.INFERENCE_DTYPE)
        for stage, (current, after) in enumerate(
            zip(sigmas[:-1], sigmas[1:], strict=True), start=1
        ):
            velocity = model(
                state.to(module.INFERENCE_DTYPE), current.expand(len(x)), source
            ).float()
            if stage in STAGES:
                clean = (
                    module.from_flow_space(state - current * velocity, x.float()) * spread + center
                )
                if stage == 30:
                    torch.testing.assert_close(clean.cpu(), reference[indices], atol=0, rtol=0)
                records[stage].append(clean.cpu())
                preview[stage].append(bytes_rgb(teacher, clean).cpu())
            state = state + (after - current) * velocity
    if smoke:
        print("final samples match", BATCH, flush=True)
        return
    CACHE.mkdir(exist_ok=True, parents=True)
    files = {}
    for stage in STAGES:
        for name, data in (("codes", records[stage]), ("rgb", preview[stage])):
            output = CACHE / f"{stage:02d}_{name}.npy"
            np.save(output, torch.cat(data).numpy())
            files[output.name] = digest(output)
    write_json(
        CACHE / "manifest.json",
        dict(
            files=files,
            settings=settings,
            indices=rows,
            sigmas=[float(sigmas[i - 1]) for i in STAGES],
            teacher=verify(BASE),
            stages=list(STAGES),
        ),
    )
    print("verified exact final samples", len(rows), flush=True)


def profile(model: torch.nn.Module, z: torch.Tensor) -> dict:
    """Time one decode of a [1,32,1,128,128] raw latent in eager mode and with CUDA graph reuse."""

    def decode() -> torch.Tensor:
        """Return unclipped [1,3,1024,1024] RGB in [0,1] units."""
        return model.decode(z)

    with torch.cuda.stream(torch.cuda.Stream()):
        eager = measure_latency(decode, 8, 35)
        peak = measure_peak_memory(decode)
        check = decode()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = decode()
        recorded = measure_latency(graph.replay, 5, 35)
        torch.testing.assert_close(check, captured, rtol=0, atol=0)
    return dict(raw=eager, replay=recorded, peak_mb=peak)


def area_error(left: torch.Tensor, right: torch.Tensor, ratio: int) -> list:
    """Return per-image PSNR after box filtering [B,3,H,W] float RGB in byte units."""
    diff = left - right
    if ratio > 1:
        diff = functional.avg_pool2d(diff, ratio)
    return (10 * torch.log10(255**2 / diff.square().mean((1, 2, 3)).clamp_min(1e-8))).tolist()


@torch.no_grad()
def evaluate(name: str, smoke: bool) -> None:
    """Compare previews on identical codes, including temporal changes and stride-eight error."""
    started = time.monotonic()
    evidence = verify(name)
    model = get_vae(name).eval().requires_grad_(False)
    manifest = read(CACHE / "manifest.json")
    assert manifest["indices"] == positions() and manifest["stages"] == list(STAGES)
    assert manifest["teacher"] == verify(BASE)
    rows = BATCH if smoke else ROWS
    values = {}
    previous = None
    for stage in STAGES:
        paths = [CACHE / f"{stage:02d}_{key}.npy" for key in ("codes", "rgb")]
        assert all(digest(p) == manifest["files"][p.name] for p in paths)
        latents, reference = [torch.from_numpy(np.load(p, mmap_mode="c")[:rows]) for p in paths]
        if stage == 1:
            sample = latents[:1].cuda().unsqueeze(2)
            torch.cuda.synchronize()
            timings = profile(model, sample)
        rendered = []
        full, half, thumbnail, profiles, delta = [], [], [], [], []
        for start in range(0, rows, BATCH):
            codes_batch = latents[start : start + BATCH].cuda()
            image = bytes_rgb(model, codes_batch)
            expected = reference[start : start + BATCH].cuda().permute(0, 3, 1, 2).float()
            actual = image.permute(0, 3, 1, 2).float()
            if name == BASE:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            full.extend(area_error(actual, expected, 1))
            half.extend(area_error(actual, expected, 2))
            thumbnail.extend(area_error(actual, expected, 4))
            profiles.append(gradient_profile((actual - expected) / 255, 8))
            if previous is not None:
                before, prior = previous
                a, b = (
                    x[start : start + BATCH].cuda().permute(0, 3, 1, 2).float()
                    for x in (before, prior)
                )
                mismatch = functional.avg_pool2d((actual - a) - (expected - b), 4)
                delta.extend(mismatch.square().mean((1, 2, 3)).sqrt().tolist())
            rendered.append(image.cpu())
        errors = torch.cat(profiles).double().mean(0)
        boundary = float((errors[0] / errors[1:].mean().clamp_min(1e-12)).sqrt())
        previous = torch.cat(rendered), reference
        values[str(stage)] = dict(
            full=full, half=half, thumbnail=thumbnail, change_error=delta, boundary=boundary
        )
        if not smoke:
            path = ACTUAL / name
            path.mkdir(exist_ok=True, parents=True)
            np.save(path / f"{stage:02d}_examples.npy", previous[0][:4].numpy())
    if not smoke:
        write_json(
            ACTUAL / name / "metrics.json",
            dict(
                name=name,
                indices=positions(),
                times=timings,
                stages=values,
                evidence=evidence,
                sigmas=manifest["sigmas"],
            ),
        )
    print(
        name,
        timings,
        [round(np.mean(s["thumbnail"]), 3) for s in values.values()],
        round(time.monotonic() - started, 1),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    if args.cache:
        cache(args.smoke)
    for name in args.models:
        evaluate(name, args.smoke)


if __name__ == "__main__":
    main()
