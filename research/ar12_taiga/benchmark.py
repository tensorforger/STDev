"""AR12 full-resolution image decoder benchmark, including translation when used."""

import argparse
import gc
import hashlib
import json
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, save_image
from stdev.benchmark.profiling import measure_latency, measure_peak_memory
from stdev.benchmark.run_files import load_run
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    MODELS_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from references import reference

PHASE = "ar12_taiga"
AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_taiga"
DIGEST = "94ccf7f80e4378a952aea5f0560eb75e7b1d4bc7f4d0ab00ccf1519ab660413b"
SAMPLES = (0, 18, 107, 203, 323, 484, 500, 641, 713, 805, 902, 995)
Decoder = Callable[[Tensor], Tensor]


def write(path: Path, record: dict) -> None:
    """Publish only complete results."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def timing(decode: Decoder, inputs: Tensor, smoke: bool) -> dict:
    """Measure normalized FP32 [N,C,h,w] CUDA codes to FP32 RGB, including any translator."""
    rows = [inputs[index : index + 1].cuda() for index in range(2 if smoke else 37)]
    for row in rows[: 1 if smoke else 6]:
        pixels = decode(row)
    torch.cuda.synchronize()
    assert pixels.shape == (1, 3, 1024, 1024) and pixels.isfinite().all()
    del pixels
    times = [
        measure_latency(lambda: decode(row), 0, 1)["mean"] for row in rows[1 if smoke else 6 :]
    ]
    memory = measure_peak_memory(lambda: decode(rows[0]))
    return dict(
        latency_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        mean_ms=float(np.mean(times)),
        times_ms=times,
        workspace_mib=memory,
    )


def evaluate(
    decode: Decoder, inputs: Tensor, destination: Path, smoke: bool, evaluator: object
) -> dict:
    """[N,C,h,w] normalized CPU FP32 means to byte-rounded Axis reconstruction scores."""
    truth = torch.from_numpy(np.load(AXIS / "rgb.npy", mmap_mode="c"))
    assert len(truth) == 1000
    start_time = time.monotonic()
    psnr = []
    mae = []
    color = []
    energies = []
    torch.manual_seed(917)
    for start in range(0, len(inputs), 8):
        codes = inputs[start : start + 8].cuda()
        pixels = decode(codes).float()
        if pixels.shape != (len(codes), 3, 1024, 1024) or not pixels.isfinite().all():
            raise ValueError(f"Invalid prediction at {start}, shape {pixels.shape}")
        rounded = pixels.clamp(0, 1).mul(255).round().div(255)
        target = truth[start : start + 8].cuda().permute(0, 3, 1, 2).float() / 255
        error = rounded - target
        mean_square = error.double().square().mean((1, 2, 3)).clamp_min(1e-12)
        psnr.extend((-10 * mean_square.log10()).tolist())
        mae.extend(error.abs().mean((1, 2, 3)).mul(255).tolist())
        color.extend(error.mean((2, 3)).abs().mean(1).mul(255).tolist())
        edge = rounded[..., 1:] - rounded[..., :-1]
        original = target[..., 1:] - target[..., :-1]
        energies.append([edge.square().sum().item(), original.square().sum().item()])
        if not smoke:
            evaluator.update(rounded)
        for offset, image in enumerate(rounded):
            if start + offset in SAMPLES:
                save_image(image, destination / f"{start + offset:04d}.png")
    scores = {} if smoke else evaluator.compute()
    predicted, actual = np.sum(energies, axis=0)
    return dict(
        **scores,
        psnr=float(np.mean(psnr)),
        rgb_mae=float(np.mean(mae)),
        color_bias=float(np.mean(color)),
        gradient_rms_ratio=float(np.sqrt(predicted / actual)),
        seconds=time.monotonic() - start_time,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", type=Path)
    parser.add_argument("--reference", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--repeat", help="Save an independent replay under this name")
    parser.add_argument("--time-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare and (bool(args.run) == bool(args.reference)):
        parser.error("Choose one run or one or more references")
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    data = ImageBenchmarkSet(AXIS, ())
    if len(data) != 1000:
        raise ValueError("Require all Axis photos")
    evaluator = None
    if not args.smoke and not args.time_only:
        evaluator = build_fid_evaluator(data, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)
    if args.prepare:
        with (AXIS / "rgb.npy").open("rb") as stream:
            print("Axis NPY sha256", hashlib.file_digest(stream, "sha256").hexdigest())
        if hashlib.sha256(np.load(AXIS / "rgb.npy", mmap_mode="r")).hexdigest() != DIGEST:
            raise ValueError("Wrong RGB crop digest")
        return
    for name in args.reference or [args.run.stem]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(917)
        before = torch.cuda.memory_allocated()
        if args.reference:
            directory = BENCHMARK_OUTPUTS_DIRECTORY / AXIS.name / f"reference_{name}"
            source, decode, configuration = reference(name)
        else:
            run = load_run(args.run)
            directory = RESEARCH_OUTPUTS_DIRECTORY / PHASE / run.get_name() / "benchmark"
            source = run.source
            decode, configuration = run.decoder(args.checkpoint, args.smoke)
            if args.checkpoint != "model":
                directory = directory / args.checkpoint
        if args.repeat:
            directory = directory / args.repeat
        if args.smoke:
            directory = DEV_DIRECTORY / PHASE / "smoke" / name / "benchmark"
        directory.mkdir(parents=True, exist_ok=True)
        filename = directory / ("timing.json" if args.time_only else "metrics.json")
        if filename.exists() and not args.smoke:
            raise FileExistsError(f"{filename} already exists, specify --repeat NAME")
        weights_mib = (torch.cuda.memory_allocated() - before) / 2**20
        metadata = json.loads((AXIS / f"{source}.json").read_text())
        assert metadata["sha256"] == DIGEST
        codes = torch.from_numpy(np.load(AXIS / f"{source}.npy", mmap_mode="c"))
        assert codes.shape == ((1000, 32, 128, 128) if source == "flux" else (1000, 24, 64, 64))
        if args.smoke:
            codes = codes[:8]
        row = dict(
            name=name,
            source=source,
            reference=bool(args.reference),
            dataset=AXIS.name,
            count=len(codes),
            seed=917,
            hff=None,
            weights_mib=weights_mib,
            **configuration,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
        )
        row.update(timing(decode, codes, args.smoke))
        print(
            name, "median ms", row["latency_ms"], "temporary MiB", row["workspace_mib"], flush=True
        )
        if not args.time_only:
            row.update(evaluate(decode, codes, directory, args.smoke, evaluator))
        row["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
        print({k: v for k, v in row.items() if k != "times_ms"}, flush=True)
        write(filename, row)
        del decode, codes


if __name__ == "__main__":
    main()
