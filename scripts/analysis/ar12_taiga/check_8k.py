"""Stress-test tiled inference on an 8K mosaic of four previously encoded 4K photos."""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_uhd import OUTPUT, execute, transfer_suffix
from large_frames import DIRECTORY


def result_path(
    folder: Path, name: str, digest: str, device: str, repeats: int, reuse: bool
) -> Path | None:
    """Keep distinct snapshots of the same run and optionally reuse an identical stress test."""
    path = folder / (name + ".json")
    if path.exists() and json.loads(path.read_bytes()).get("sha256") != digest:
        path = folder / (name + "_" + digest[:16] + ".json")
    if path.exists():
        record = json.loads(path.read_bytes())
        if (
            reuse
            and record.get("sha256") == digest
            and len(record["calls"]) == repeats
            and record["device"] == device
        ):
            print("Retained", path, flush=True)
            return None
        raise FileExistsError(path)
    return path


def mosaic(source: str, portrait: bool) -> Tensor:
    """Four landscape or portrait 4K NCHW means to one FP32 [1,C,H/s,W/s] mosaic at 8K."""
    records = json.loads((DIRECTORY / "manifest.json").read_text())
    images = [record for record in records if (record["height"] > record["width"]) == portrait]
    codes = []
    for record in images[:4]:
        path = DIRECTORY / record["path"].replace("rgb_", source + "_")
        codes.append(torch.from_numpy(np.load(path)).float())
    if len(codes) != 4:
        raise ValueError("Prepare the 4K tiling set first")
    return torch.cat((torch.cat(codes[:2], 3), torch.cat(codes[2:], 3)), 2)


@torch.inference_mode()
def check(
    package: Path,
    core: int,
    repeats: int,
    portrait: bool,
    offload: bool,
    optimized: bool = False,
    reuse: bool = False,
    pin_tokens: bool = False,
    token_group: int = 4,
    mask_partial: bool = False,
) -> None:
    """Report latency and PyTorch allocations. A code mosaic has no corresponding quality reference."""
    if repeats < 1 or core < 64 or core % 64:
        raise ValueError((core, repeats))
    transfer_suffix(offload, pin_tokens, token_group)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    decoder = TaigaDecoder(package, mask_partial=mask_partial)
    if optimized:
        decoder = decoder.accelerated()
    weights = torch.cuda.memory_allocated() - before
    inputs = mosaic(decoder.source, portrait).to(decoder.device)
    size = (7680, 4320) if portrait else (4320, 7680)
    if tuple(value * decoder.stride for value in inputs.shape[-2:]) != size:
        raise ValueError(inputs.shape)
    enabled = offload and decoder.metadata["architecture"] != "direct"
    if not enabled:
        pin_tokens, token_group = False, 4
    with package.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    mode = "host" if enabled else "device"
    name = f"mosaic_{size[0]}_{decoder.metadata['run']}_{core}_{mode}"
    name += transfer_suffix(enabled, pin_tokens, token_group)
    if optimized:
        name += "_optimized"
    if mask_partial:
        name += "_masked"
    path = result_path(OUTPUT, name, digest, torch.cuda.get_device_name(), repeats, reuse)
    if path is None:
        return

    def render(codes: Tensor, tile: int) -> Tensor:
        """Normalized CUDA means [1,C,h,w] to assembled CPU RGB [1,3,H,W], FP32 unit scale."""
        return decoder.decode(
            codes,
            core=tile,
            destination="cpu",
            seed=917,
            offload_tokens=enabled,
            pin_tokens=pin_tokens,
            token_group=token_group,
        )

    times = []
    for index in range(repeats + 1):
        result, stats = execute(render, inputs, core)
        if (
            result.shape != (1, 3, *size)
            or result.dtype != torch.float32
            or not result.isfinite().all()
        ):
            raise ValueError("Invalid 8K reconstruction")
        if index:
            times.append(stats)
        del result
    data = dict(
        package=package.name,
        sha256=digest,
        run=decoder.metadata["run"],
        device=torch.cuda.get_device_name(),
        height=size[0],
        width=size[1],
        source=decoder.source,
        effort=decoder.effort,
        protocol="4x 4K latent mosaic, BF16, CPU output, seed 917, one warmup",
        weights_mib=weights / 2**20,
        inputs_mib=inputs.numel() * inputs.element_size() / 2**20,
        core=core,
        offload_tokens=enabled,
        pin_tokens=pin_tokens,
        token_group=token_group,
        optimized=optimized,
        median_ms=statistics.median(row["latency_ms"] for row in times),
        workspace_mib=max(row["workspace_mib"] for row in times),
        peak_mib=max(row["allocated_mib"] for row in times),
        calls=times,
    )
    if mask_partial:
        data["mask_partial"] = True
    OUTPUT.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(".pending")
    with temporary.open("x") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(name, data["median_ms"], data["workspace_mib"], data["peak_mib"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("packages", type=Path, nargs="+")
    parser.add_argument("--core", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--portrait", action="store_true")
    parser.add_argument("--offload-tokens", action="store_true")
    parser.add_argument("--pin-tokens", action="store_true")
    parser.add_argument("--token-group", type=int, default=4)
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--mask-partial", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="Keep an identical completed run")
    args = parser.parse_args()
    for path in args.packages:
        check(
            path,
            args.core,
            args.repeats,
            args.portrait,
            args.offload_tokens,
            args.optimized,
            args.reuse,
            args.pin_tokens,
            args.token_group,
            args.mask_partial,
        )


if __name__ == "__main__":
    main()
