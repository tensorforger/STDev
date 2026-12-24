"""Compare CPU-resident inputs and solver state to full CUDA decoding at 4K and measure 8K allocations."""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_8k import mosaic
from check_uhd import DIRECTORY, accuracy, difference, execute

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"


def noise_field(decoder: TaigaDecoder, codes: Tensor, seed: int) -> Tensor | None:
    """CPU [B,C,H/s,W/s] means to CUDA-seeded FP32 noise [B,32,H/8,W/8] in RAM for stochastic models."""
    if decoder.metadata["architecture"] == "direct":
        return None
    stride = decoder.stride // 8
    generator = torch.Generator(device=decoder.device).manual_seed(seed)
    draw = torch.randn(
        len(codes),
        32,
        stride * codes.shape[2],
        stride * codes.shape[3],
        dtype=torch.float32,
        device=decoder.device,
        generator=generator,
    )
    return (draw * decoder.model.noise).cpu()


@torch.inference_mode()
def check(
    package: Path,
    core: int,
    group: int,
    pin: bool,
    portrait: bool,
    large: bool,
    tag: str,
    repeats: int = 0,
    reuse: bool = False,
    mask_partial: bool = False,
) -> None:
    """Compare unclipped errors against a full GPU pass at a matched draw on one real image."""
    before = torch.cuda.memory_allocated()
    decoder = TaigaDecoder(package, mask_partial=mask_partial).accelerated()
    if decoder.metadata["architecture"] == "direct" and (pin or group != 4):
        raise ValueError("Direct models require no token transfer")
    weights = (torch.cuda.memory_allocated() - before) / 2**20
    run = decoder.metadata["run"]
    path = ROOT / "fusion" / f"state_{run}_{'tall' if portrait else 'wide'}_{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with package.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.exists():
        record = json.loads(path.read_bytes())
        if (
            reuse
            and record.get("mask_partial", False) == mask_partial
            and record["sha256"] == digest
            and record["gpu"] == torch.cuda.get_device_name()
            and record["core"] == core
            and record["pin"] == pin
            and record["group"] == group
            and record["repeats"] == max(1, repeats)
            and record["warmups"] == int(bool(repeats))
            and ("8k" in record) == large
        ):
            print("Retained", path, flush=True)
            return
        raise FileExistsError(path)
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    frame = next(r for r in manifest if (r["height"] > r["width"]) == portrait)
    means = torch.from_numpy(
        np.load(DIRECTORY / frame["path"].replace("rgb_", decoder.source + "_"))
    )
    truth = torch.from_numpy(np.load(DIRECTORY / frame["path"])).permute(0, 3, 1, 2).float() / 255
    seed = 917
    noise = noise_field(decoder, means, seed)
    reference = decoder.decode(means, seed=seed, destination="cpu")

    def render(codes: Tensor, tile: int) -> Tensor:
        """Host [B,C,H/s,W/s] means to host FP32 nominal unit RGB [B,3,H,W]."""
        return decoder.decode(
            codes,
            core=tile,
            destination="cpu",
            noise=noise,
            offload_state=True,
            pin_tokens=pin,
            token_group=group,
        )

    for size in ("4k", "8k") if large else ("4k",):
        if size == "8k":
            means = mosaic(decoder.source, portrait)
            noise = noise_field(decoder, means, seed)
        observations = []
        for index in range(repeats + 1):
            sample, record = execute(render, means, core)
            if not repeats or index:
                observations.append(record)
            if index < repeats:
                del sample
        metrics = {
            key: (statistics.median if key == "latency_ms" else max)(
                item[key] for item in observations
            )
            for key in observations[0]
        }
        expected = (1, 3, means.shape[-2] * decoder.stride, means.shape[-1] * decoder.stride)
        if sample.shape != expected or not torch.isfinite(sample).all():
            raise ValueError((sample.shape, expected))
        metrics.update(height=sample.shape[2], width=sample.shape[3])
        if size == "4k":
            full = accuracy(reference, truth)
            metrics.update(**difference(sample, reference, core), **accuracy(sample, truth))
            if metrics["mae"] >= 1 or abs(metrics["psnr"] - full["psnr"]) >= 0.1:
                raise ValueError((full, metrics))
            del reference, truth
            result = dict(
                run=run,
                source=decoder.source,
                frame=frame["path"],
                seed=seed,
                sha256=digest,
                weights_mib=weights,
                mask_partial=mask_partial,
                group=group,
                pin=pin,
                core=core,
                offload_tokens=decoder.metadata["architecture"] != "direct",
                warmups=int(bool(repeats)),
                repeats=len(observations),
                full=full,
                gpu=torch.cuda.get_device_name(),
            )
        result[size] = metrics
        result[size + "_calls"] = observations
        print(run, size, metrics, flush=True)
        del sample
    temporary = path.with_suffix(".pending")
    with temporary.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--core", type=int, default=512)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--portrait", action="store_true")
    parser.add_argument("--large", action="store_true")
    parser.add_argument(
        "--repeats", type=int, default=0, help="Warm once and repeat, or 0 for a single cold call"
    )
    parser.add_argument("--tag", default="initial")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--mask-partial", action="store_true")
    args = parser.parse_args()
    if not args.tag.isalnum() or args.repeats < 0:
        parser.error("Use an alphanumeric tag and a nonnegative repeat count")
    check(
        args.package,
        args.core,
        args.group,
        args.pin,
        args.portrait,
        args.large,
        args.tag,
        args.repeats,
        args.reuse,
        args.mask_partial,
    )
