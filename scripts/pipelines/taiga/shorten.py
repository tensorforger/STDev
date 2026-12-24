"""Select a shallower Taiga flow on screened training means and prepare it for RGB tuning."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.pipelines.taiga.depth import calibrate, distance, sample, select_blocks
from stdev.pipelines.taiga.gains import apply_gains, fit_gains
from stdev.pipelines.taiga.medium_inputs import fold, recalibrate
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).parent))
from adapt import description, digest, restore, training_file
from initialize import OUTPUT, construct, write


def shorten(
    path: Path,
    native: Path,
    rows: list[int],
    fit: int,
    depth: int,
    size: int,
    batch: int,
    seed: int,
    device: torch.device,
    gain_steps: int = 0,
    readout_fit: str | None = None,
) -> tuple[Transport, dict]:
    """Retain FP32 weights after choosing an even layer count by a BF16 prefix fit."""
    if gain_steps < 0:
        raise ValueError("Choose a nonnegative number of gain updates")
    info = description(path)
    model = restore(path)
    if not isinstance(model, Transport) or depth >= len(model.predictor.blocks):
        raise ValueError("Choose a variable-time decoder and fewer predictor blocks")
    if readout_fit is not None and (
        readout_fit not in ("sampled", "combined") or model.native_skip or model.readout != "medium"
    ):
        raise ValueError("Readout calibration needs a WiT with no existing extra input channels")
    data = np.load(training_file(str(native)), mmap_mode="r", allow_pickle=False)
    if (
        data.ndim != 4
        or data.dtype.kind != "f"
        or data.shape[1] != model.align.in_channels
        or not 0 < fit < len(rows)
        or len(set(rows)) != len(rows)
        or min(rows) < 0
        or max(rows) >= len(data)
    ):
        raise ValueError("Supply distinct eligible rows in the normalized training code array")
    subset = np.ascontiguousarray(data[rows])
    if not np.isfinite(subset).all():
        raise ValueError("Nonfinite training inputs")
    model = (
        model.eval()
        .requires_grad_(False)
        .to(device=device, dtype=torch.bfloat16, memory_format=torch.channels_last)
    )
    records = calibrate(model, torch.from_numpy(subset), fit, depth, size, batch, seed)
    kept = records[-1]["indices"]
    pruning = dict(
        parent_sha256=digest(path),
        native_sha256=hashlib.sha256(subset).hexdigest(),
        rows=rows,
        fit_count=fit,
        seed=seed,
        region=size,
        batch=batch,
        records=records,
        indices=kept,
    )
    state = select_blocks(load_file(path), kept)
    network = info["network"] | dict(depth=depth)
    if gain_steps or readout_fit:
        random = torch.Generator(device=device).manual_seed(seed)
        frames = torch.from_numpy(subset)
        with torch.no_grad():
            training, check = [
                [sample(model, group, size, random) for group in part.split(batch)]
                for part in (frames[:fit], frames[fit:])
            ]
        model.predictor.blocks = torch.nn.ModuleList(model.predictor.blocks[i] for i in kept)
        if gain_steps:
            gains = fit_gains(model, training, gain_steps)
            state = apply_gains(state, gains)
            model.load_state_dict(state, strict=True)
            pruning.update(
                gain_steps=gain_steps,
                gains=gains,
                adjusted_fit=distance(model, training),
                adjusted_check=distance(model, check),
            )
        if readout_fit:
            combined = readout_fit == "combined"
            coefficients = recalibrate(model, training, frames[:fit], combined)
            state = fold(state, coefficients)
            pruning.update(
                readout_fit=readout_fit,
                projection_sha256=hashlib.sha256(coefficients.numpy().tobytes()).hexdigest(),
            )
            network["native_skip"] = combined
    spec = info | dict(network=network, fit=dict(previous=info["fit"], pruning=pruning))
    output = construct(spec)
    output.load_state_dict(state, strict=True)
    return output, spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument(
        "--native", type=Path, required=True, help="Normalized .npy under the training root"
    )
    parser.add_argument("--rows", type=Path, help="JSON array of eligible row numbers")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--check", type=int, default=32)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=114205)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument(
        "--gain-steps",
        type=int,
        default=0,
        help="Refit two residual gains per retained layer on the fit rows",
    )
    parser.add_argument(
        "--readout-fit",
        choices=("sampled", "combined"),
        help="Refit both WiT projections after shortening. Combined also adds direct native channels.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--name", required=True, help="Name for the output initialization")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Use letters, digits and underscores in the name")
    output = OUTPUT / f"{args.name}.safetensors"
    if output.exists():
        raise FileExistsError(output)
    length = args.count + args.check
    if min(args.count, args.check, args.threads) < 1:
        parser.error("Use positive lengths and thread count")
    rows = json.loads(args.rows.read_bytes()) if args.rows else list(range(length))
    if not isinstance(rows, list) or len(rows) < length or any(type(i) != int for i in rows):
        parser.error("Supply enough eligible integer indices")
    torch.set_num_threads(args.threads)
    model, spec = shorten(
        args.initial,
        args.native,
        rows[:length],
        args.count,
        args.depth,
        args.size,
        args.batch,
        args.seed,
        torch.device(args.device),
        args.gain_steps,
        args.readout_fit,
    )
    write(model, output, spec)
    print(output, json.dumps(spec["fit"]["pruning"], indent=2))


if __name__ == "__main__":
    main()
