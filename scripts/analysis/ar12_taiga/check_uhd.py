"""Measure real 4K tile overhead, numerical error and seam discontinuities."""

import argparse
import hashlib
import importlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from large_frames import COUNT, DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "uhd"
Render = Callable[[Tensor, int], Tensor]


def transfer_suffix(offload: bool, pin: bool, group: int) -> str:
    """Keep the original measurement names when using the default host transfer."""
    if group < 1 or (not offload and (pin or group != 4)):
        raise ValueError(
            "Choose a positive block group and enable host offload for transfer settings"
        )
    return ("_pin" if pin else "") + (f"_group{group}" if group != 4 else "")


def photo_path(folder: Path, key: str, digest: str | None, device: str, reuse: bool) -> Path | None:
    """Reuse only the same package with matching geometry, GPU and sampling protocol."""
    path = folder / (key + ".json")
    if path.exists() and digest and json.loads(path.read_bytes()).get("sha256") != digest:
        path = folder / (key + "_" + digest[:16] + ".json")
    if path.exists():
        record = json.loads(path.read_bytes())
        if (
            reuse
            and digest
            and record.get("sha256") == digest
            and record["gpu"] == device
            and record["first_seed"] == 917
            and len(record["rows"]) == record["count"] * len(record["summary"])
        ):
            print("Retained", path, flush=True)
            return None
        raise FileExistsError(path)
    return path


def load(number: int, checkpoint: str, precision: str, device: str) -> tuple[str, Render, int]:
    """Load a trained decoder with common tile semantics, including an optional CPU destination."""
    identity = f"run_{number:04d}"
    run = load_run(PHASE / "runs" / f"{identity}.py")
    model = run.plan.build(initialize=False)
    model.load_state_dict(
        load_file(run.plan.output() / "checkpoints" / f"{checkpoint}.safetensors"), strict=True
    )
    backend = "tile_v1" if run.plan.architecture == "pyramid_v1" else run.plan.architecture
    decode = importlib.import_module(backend).decode
    baseline = torch.cuda.memory_allocated()
    model.requires_grad_(False).eval().to(
        device="cuda", dtype=getattr(torch, precision), memory_format=torch.channels_last
    )
    weights = torch.cuda.memory_allocated() - baseline

    def render(codes: Tensor, core: int) -> Tensor:
        """Normalized [1,C,h,w] CUDA mean → FP32 nominal unit RGB, [1,3,H,W] on selected device."""
        return decode(model, codes, core=core, destination=device)

    return run.source, render, weights


def execute(render: Render, codes: Tensor, core: int) -> tuple[Tensor, dict]:
    """Render [1,C,h,w] means on the input device and return [1,3,H,W] unit RGB on CPU with statistics."""
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pixels = render(codes, core)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    maximum = torch.cuda.max_memory_allocated()
    stats = dict(
        latency_ms=elapsed * 1000,
        workspace_mib=(maximum - baseline) / 2**20,
        allocated_mib=maximum / 2**20,
    )
    return pixels.cpu(), stats


def accuracy(pixels: Tensor, truth: Tensor) -> dict:
    """RGB [1,3,H,W] in unit range to reference PSNR and average channel bias in RGB levels."""
    error = pixels.clamp(0, 1) - truth
    return dict(
        psnr=-10 * error.square().mean().clamp_min(1e-12).log10().item(),
        bias=error.mean((2, 3)).abs().mean().item() * 255,
    )


def difference(pixels: Tensor, full: Tensor, core: int) -> dict:
    """Compare full and tiled [1,3,H,W] unclipped RGB in nominal unit range, in byte levels."""
    error = (pixels - full) * 255
    vertical = error[..., core::core, :] - error[..., core - 1 : -1 : core, :]
    horizontal = error[..., core::core] - error[..., core - 1 : -1 : core]
    boundary = torch.cat([vertical.flatten(), horizontal.flatten()])
    interior = error[..., 1:] - error[..., :-1]
    errors = error.abs()
    return dict(
        seam_gradient_mae=boundary.abs().mean().item(),
        seam_gradient_max=boundary.abs().max().item(),
        gradient_mae=interior.abs().mean().item(),
        mae=errors.mean().item(),
        maximum=errors.max().item(),
    )


def check(
    number: int | Path,
    checkpoint: str,
    precision: str,
    cores: list[int],
    limit: int,
    device: str,
    offload: bool = False,
    optimized: bool = False,
    pin_tokens: bool = False,
    token_group: int = 4,
    reuse: bool = False,
    mask_partial: bool = False,
) -> None:
    """For each source, warm each orientation before timing and preserve all frame statistics."""
    digest = None
    transfer_suffix(offload, pin_tokens, token_group)
    if isinstance(number, Path):
        with number.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        baseline = torch.cuda.memory_allocated()
        decoder = TaigaDecoder(number, dtype=getattr(torch, precision), mask_partial=mask_partial)
        if optimized:
            decoder = decoder.accelerated()
        offload = offload and decoder.metadata["architecture"] != "direct"
        if not offload:
            pin_tokens, token_group = False, 4
        source = decoder.source
        weights = torch.cuda.memory_allocated() - baseline
        checkpoint = number.stem
        number = int(decoder.metadata["run"].split("_")[1])

        def render(codes: Tensor, core: int) -> Tensor:
            """Normalized means [B,C,h,w] to unit-scale FP32 [B,3,H,W] on the specified destination."""
            return decoder.decode(
                codes,
                core=core,
                destination=device,
                offload_tokens=offload and core > 0,
                pin_tokens=pin_tokens and core > 0,
                token_group=token_group if core else 4,
            )
    else:
        if offload or optimized or mask_partial:
            raise ValueError("Host token offload, masking and optimized kernels require packages")
        source, render, weights = load(number, checkpoint, precision, device)
    key = f"run_{number:04d}_{checkpoint}_{precision}_{device}_{limit}_" + "_".join(map(str, cores))
    if offload:
        key += "_offload" + transfer_suffix(offload, pin_tokens, token_group)
    if optimized:
        key += "_optimized"
    if mask_partial:
        key += "_masked"
    output = photo_path(OUTPUT, key, digest, torch.cuda.get_device_name(), reuse)
    if output is None:
        return
    raw_manifest = (DIRECTORY / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    entries = []
    seen = set()
    indices = [i + offset for i in range(COUNT // 2) for offset in (0, COUNT // 2)][:limit]
    for index in indices:
        item = manifest[index]
        means = np.load(DIRECTORY / item["path"].replace("rgb_", source + "_"))
        codes = torch.as_tensor(means, device="cuda")
        truth = (
            torch.from_numpy(np.load(DIRECTORY / item["path"])).permute(0, 3, 1, 2).float() / 255
        )
        size = truth.shape[-2:]
        if size not in seen:
            for core in [0, *cores]:
                render(codes, core)
            seen.add(size)
        torch.manual_seed(917 + index)
        full, stats = execute(render, codes, 0)
        row = dict(index=index, core=0, **stats, **accuracy(full, truth))
        entries.append(row)
        for core in cores:
            torch.manual_seed(917 + index)
            tiled, stats = execute(render, codes, core)
            row = dict(
                index=index,
                core=core,
                **stats,
                **accuracy(tiled, truth),
                **difference(tiled, full, core),
            )
            entries.append(row)
            del tiled
        del full, codes
    summary = {}
    for core in [0, *cores]:
        group = [r for r in entries if r["core"] == core]
        numbers = {}
        for key in group[0].keys() - {"core", "index"}:
            combine = np.mean
            if key in ("maximum", "seam_gradient_max", "allocated_mib", "workspace_mib"):
                combine = np.max
            elif key == "latency_ms":
                combine = np.median
            numbers[key] = float(combine([row[key] for row in group]))
        summary[str(core)] = numbers
    payload = dict(
        number=number,
        manifest=hashlib.sha256(raw_manifest).hexdigest(),
        source=source,
        precision=precision,
        checkpoint=checkpoint,
        sha256=digest,
        device=device,
        gpu=torch.cuda.get_device_name(),
        weights_mib=weights / 2**20,
        count=len(indices),
        first_seed=917,
        offload_tokens=offload,
        pin_tokens=pin_tokens,
        token_group=token_group,
        optimized=optimized,
        summary=summary,
        rows=entries,
    )
    if mask_partial:
        payload["mask_partial"] = True
    OUTPUT.mkdir(exist_ok=True, parents=True)
    temporary = output.with_suffix(".pending")
    if output.exists():
        raise FileExistsError(output)
    with temporary.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False, sort_keys=True) + "\n")
    temporary.replace(output)
    print(key, json.dumps(summary, sort_keys=True), flush=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", type=int)
    parser.add_argument("--packages", nargs="+", type=Path, default=[])
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument(
        "--precision", choices=["bfloat16", "float16", "float32"], default="bfloat16"
    )
    parser.add_argument("--cores", nargs="+", type=int, default=[512, 1024])
    parser.add_argument("--count", type=int, choices=range(1, COUNT + 1), default=COUNT)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--offload-tokens", action="store_true")
    parser.add_argument("--pin-tokens", action="store_true")
    parser.add_argument("--token-group", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="Keep an identical package check")
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--mask-partial", action="store_true")
    args = parser.parse_args()
    if not args.runs and not args.packages:
        parser.error("Choose run numbers or exported decoder files")
    if not all(0 < core <= 2048 and core % 64 == 0 for core in args.cores):
        parser.error("Use a multiple of 64 from 64 through 2048 pixels")
    for number in [*args.runs, *args.packages]:
        check(
            number,
            args.checkpoint,
            args.precision,
            args.cores,
            args.count,
            args.device,
            args.offload_tokens,
            args.optimized,
            args.pin_tokens,
            args.token_group,
            args.reuse,
            args.mask_partial,
        )


if __name__ == "__main__":
    main()
