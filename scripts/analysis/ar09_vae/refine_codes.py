"""Measure recoverable pixel error by optimizing each 256² code while freezing the decoder."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from noise import model_for
from teacher_context import INDICES, OUTPUT, center, load, training_images

STEPS = (0, 1, 4, 8, 16, 32, 64)
TARGETS = ("flux2", "kvae")


def squared_norm(values: torch.Tensor) -> torch.Tensor:
    """Mean squared magnitude for each row in [N,...] CPU float tensors, returning [N]."""
    return values.flatten(1).square().mean(1)


def experiment(name: str, final: int, evaluations: int) -> dict:
    start = time.monotonic()
    model = model_for(name, "cpu")
    if name in TARGETS:
        model = model.model
    model.eval().to(memory_format=torch.channels_last).requires_grad_(False)
    codes = load(name, 256).float()
    channel_scale = codes.std((0, 2, 3), keepdim=True, correction=0)
    assert (channel_scale > 0).all()
    teachers = {other: load(other, 256).float() for other in TARGETS}
    photos = center(training_images(), 256) * 0.5 + 0.5

    def decode(z: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,32,32] means to clipped [B,3,256,256] RGB on [0,1] without rounding."""
        z = z.contiguous(memory_format=torch.channels_last)
        if name == "flux2":
            output = model.decoder(model.post_quant_conv(z))
        elif name == "kvae":
            output = model.decode(z)
        else:
            output = model.reconstruct(z)
        return (output * 0.5 + 0.5).clamp(0, 1)

    measurements = {step: [] for step in STEPS if step <= final}
    for lo in range(0, len(codes), 4):
        index = slice(lo, lo + 4)
        initial = codes[index]
        target = photos[index]
        offset = torch.zeros_like(initial).requires_grad_(True)
        optimizer = torch.optim.LBFGS(
            [offset],
            lr=1,
            max_iter=1,
            max_eval=evaluations,
            history_size=10,
            tolerance_grad=0,
            tolerance_change=0,
            line_search_fn="strong_wolfe",
        )
        calls = 0

        def closure() -> torch.Tensor:
            """Return the scalar sum of per-image log MSE for the current batch."""
            nonlocal calls
            optimizer.zero_grad(set_to_none=True)
            estimate = decode(initial + offset * channel_scale)
            score = squared_norm(estimate - target).clamp_min(1e-12).log().sum()
            score.backward()
            calls += 1
            return score

        for step in range(final + 1):
            if step:
                optimizer.step(closure)
            if step not in measurements:
                continue
            with torch.no_grad():
                latent = initial + offset * channel_scale
                prediction = decode(latent)
                delta = prediction - target
                mse = squared_norm(delta)
                assert mse.isfinite().all() and (mse > 0).all()
                values = {
                    "mse": mse,
                    "psnr": -10 * mse.log10(),
                    "abs_error": delta.abs().flatten(1).mean(1),
                    "shift": squared_norm(offset).sqrt(),
                    "mean_shift": squared_norm(offset.mean((2, 3))).sqrt(),
                    "max_movement": offset.abs().flatten(1).max(1).values,
                    "calls": torch.full_like(mse, calls),
                }
                for teacher in teachers:
                    values[f"to_{teacher}"] = squared_norm(latent - teachers[teacher][index])
                for i in range(len(initial)):
                    measurements[step].append(
                        {key: float(value[i]) for key, value in values.items()}
                    )
        print(name, lo + len(initial), round(time.monotonic() - start, 1), calls, flush=True)
    records = dict(
        max_evaluations=evaluations,
        name=name,
        indices=INDICES.tolist(),
        seconds=time.monotonic() - start,
        measurements=measurements,
    )
    for step, rows in measurements.items():
        assert len(rows) == len(INDICES)
        for row in rows:
            assert all(math.isfinite(value) for value in row.values())
    return records


def summarize(records: dict) -> None:
    initial = None
    for step, rows in records["measurements"].items():
        values = {key: np.array([row[key] for row in rows]) for key in rows[0]}
        if initial is None:
            initial = values
        delta = values["psnr"] - initial["psnr"]
        print(
            records["name"],
            step,
            *[
                round(x, 5)
                for x in [
                    values["psnr"].mean(),
                    delta.mean(),
                    delta.std(ddof=1) / np.sqrt(len(rows)),
                    values["shift"].mean(),
                    values["mean_shift"].mean(),
                    values["abs_error"].mean() * 255,
                    values["to_flux2"].mean(),
                    values["to_kvae"].mean(),
                    values["calls"].mean(),
                ]
            ],
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--steps", type=int, choices=STEPS[1:], default=16)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--evaluations", type=int, default=12, choices=(1, 12))
    args = parser.parse_args()
    print("model step psnr change se shift mean_shift error_255 to_flux2 to_kvae calls")
    for name in args.models:
        tag = "" if args.evaluations == 1 else f"_wolfe{args.evaluations}"
        destination = OUTPUT / name / f"refined_{args.steps}{tag}.json"
        if args.report_only:
            records = json.loads(destination.read_text())
        else:
            records = experiment(name, args.steps, args.evaluations)
            destination.write_text(json.dumps(records, indent=2, allow_nan=False))
        summarize(records)


if __name__ == "__main__":
    main()
