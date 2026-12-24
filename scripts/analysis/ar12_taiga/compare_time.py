"""Repeat the primary timing protocol in shuffled blocks on one physical GPU."""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.replay import CudaDecoder
from stdev.vaes.taiga import EFFORTS, SOURCES, TaigaDecoder

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from benchmark import AXIS, DIGEST, timing
from interface import Decoder
from references import reference

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "timing"


@dataclass
class Method:
    name: str
    decode: Decoder
    info: dict


def load_source(source: str) -> Tensor:
    """Normalized native CPU means for all 1,000 images, FP32 [1000,C,h,w]."""
    meta = json.loads((AXIS / f"{source}.json").read_text())
    if meta["sha256"] != DIGEST:
        raise ValueError("Mismatched benchmark inputs")
    codes = torch.from_numpy(np.load(AXIS / f"{source}.npy", mmap_mode="c"))
    channels, stride = SOURCES[source]
    if codes.dtype != torch.float32 or codes.shape != (
        1000,
        channels,
        1024 // stride,
        1024 // stride,
    ):
        raise ValueError(codes.shape)
    return codes


def graph_info(
    replay: CudaDecoder, codes: Tensor, baseline: Decoder, *, fused: bool, optimized: bool = False
) -> dict:
    """Check graph output against eager on three separate normalized [1,C,h,w] native examples."""
    errors = []
    for index in (0, 8, 21):
        row = codes[index : index + 1].cuda()
        if replay.noise is None:
            eager = baseline(row)
            captured = replay(row)
        else:
            field = torch.randn_like(replay.noise) * replay.noise_scale
            eager = baseline(row, noise=field)
            captured = replay(row, noise=field)
        difference = (eager - captured).abs().float()
        errors.append(
            dict(
                mean=difference.mean().item() * 255,
                maximum=difference.max().item() * 255,
                rms=difference.square().mean().sqrt().item() * 255,
            )
        )
        if optimized:
            if not torch.isfinite(difference).all() or errors[-1]["rms"] > 2:
                raise ValueError(errors)
        elif not fused:
            torch.testing.assert_close(eager, captured, atol=1e-5, rtol=1e-5)
        elif not torch.isfinite(difference).all() or errors[-1]["mean"] > 0.1:
            raise ValueError(errors)
    return dict(
        graph=True,
        fused=fused,
        optimized=optimized,
        pool_mib=replay.pool_bytes / 2**20,
        replay_errors=errors,
    )


def alternatives(args: argparse.Namespace, codes: Tensor) -> list[Method]:
    """Load each reference and decoder once, using the same set of [1000,C,h,w] native means."""
    methods = []
    example = codes[:1].cuda()
    for name in [args.source + "_stock", *args.also]:
        family, decode, info = reference(name)
        if family != args.source:
            raise ValueError(name)
        methods.append(Method(name, decode, info | {"graph": False}))
        if args.capture_baselines:
            if info.get("noise") is not None:
                raise ValueError("Only capture deterministic references")
            replay = CudaDecoder(decode, example)
            metadata = graph_info(replay, codes, decode, fused=False)
            methods.append(Method(name + "_graph", replay, info | metadata))
    for path in args.packages:
        decoder = TaigaDecoder(path)
        if decoder.source != args.source:
            raise ValueError(path)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        spec = decoder.metadata
        key = spec["run"] + "_" + spec["effort"]
        info = dict(
            name=path.name, sha256=digest, network=spec["network"], checkpoint=spec["checkpoint"]
        )
        methods.append(Method(key, decoder.decode, info | {"graph": False}))
        if decoder.effort in args.capture:
            fused = getattr(decoder.model, "kind", None) == "preview" and not args.unfused
            replay = decoder.capture(example, fuse_preview=fused)
            metadata = graph_info(replay, codes, decoder.decode, fused=fused)
            suffix = "_fused_graph" if fused else "_graph"
            methods.append(Method(key + suffix, replay, info | metadata))
            if args.optimized:
                context = args.fused_context and decoder.effort == "low"
                rgb = args.fused_rgb and context
                replay = decoder.capture(
                    example, optimized=True, fused_context=context, fused_rgb=rgb
                )
                metadata = graph_info(replay, codes, decoder.decode, fused=False, optimized=True)
                if context:
                    metadata.update(fused_context=True)
                if rgb:
                    metadata.update(fused_rgb=True, fresh_rgb=replay.final_projection is not None)
                suffix = (
                    ("_context" if context else "") + ("_rgb" if rgb else "") + "_optimized_graph"
                )
                methods.append(Method(key + suffix, replay, info | metadata))
    if len(set(m.name for m in methods)) != len(methods):
        raise ValueError("Duplicate method names")
    return methods


def summarize(blocks: list[dict]) -> dict:
    """Pool synchronized wall times and preserve per-block medians for clock-drift checks."""
    latencies = np.asarray([b["times_ms"] for b in blocks])
    if latencies.shape[1] != 31 or not np.isfinite(latencies).all() or latencies.min() <= 0:
        raise ValueError("Invalid latency measurement")
    return dict(
        calls=latencies.size,
        median_ms=float(np.median(latencies)),
        p95_ms=float(np.percentile(latencies, 95)),
        block_medians=[b["latency_ms"] for b in blocks],
        workspace_mib=max(b["workspace_mib"] for b in blocks),
        blocks=blocks,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=tuple(SOURCES))
    parser.add_argument("packages", nargs="+", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--also", nargs="*", default=[])
    parser.add_argument("--capture", choices=EFFORTS, nargs="*", default=["low", "medium"])
    parser.add_argument("--capture-baselines", action="store_true")
    parser.add_argument("--unfused", action="store_true")
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument(
        "--fused-context", action="store_true", help="Use fused input packing for optimized Low"
    )
    parser.add_argument(
        "--fused-rgb", action="store_true", help="Project directly to full-resolution Low RGB"
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.fused_rgb and not args.fused_context:
        parser.error("Use --fused-context with --fused-rgb")
    if args.fused_context and (not args.optimized or "low" not in args.capture):
        parser.error("Fused context requires --optimized and Low in --capture")
    if not 1 <= args.repeats <= 1000 // 37 or not args.name.replace("_", "").isalnum():
        parser.error("Choose a valid experiment name and repeat count")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = OUTPUT / f"{args.source}_{args.name}.json"
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(917)
    codes = load_source(args.source)
    methods = alternatives(args, codes)
    schedules = []
    rng = np.random.default_rng(917)
    samples = {m.name: [] for m in methods}
    for block in range(args.repeats):
        order = rng.permutation(len(methods)).tolist()
        schedules.append([methods[i].name for i in order])
        for index in order:
            method = methods[index]
            torch.manual_seed(917 + block)
            measurement = timing(method.decode, codes[37 * block : 37 * (block + 1)], False)
            samples[method.name].append(measurement)
            print(block, method.name, round(measurement["latency_ms"], 4), flush=True)
    records = {m.name: m.info | summarize(samples[m.name]) for m in methods}
    result = dict(
        source=args.source,
        dataset=AXIS.name,
        device=torch.cuda.get_device_name(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        torch=torch.__version__,
        seed=917,
        hff=None,
        orders=schedules,
        results=records,
    )
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(path)


if __name__ == "__main__":
    main()
