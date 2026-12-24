"""Check whether an extra flow step helps after training a decoder at two calls."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import MODELS_DIRECTORY
from stdev.pipelines.flux2.model import shift_sigmas
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_schedule import OUTPUT, batch_inputs, compare, load


def schedules(flow: Transport) -> dict[str, tuple[int, float, float]]:
    """Compare the training schedule against extra evaluations with fixed or aligned time."""
    if flow.calls != 2:
        raise ValueError("Use a two-call model")
    final_time = flow.shift / (1 + flow.shift)
    methods = {
        "trained": (2, flow.shift, flow.correction),
        "less_correction": (2, flow.shift, 0.55),
    }
    for n in (3, 4):
        adjusted = (n - 1) * flow.shift
        times = shift_sigmas(torch.linspace(1, 0, n + 1), adjusted)
        if abs(float(times[-2]) - final_time) > 1e-6:
            raise AssertionError(times)
        methods[f"unchanged_{n}"] = (n, flow.shift, flow.correction)
        methods[f"aligned_{n}"] = (n, adjusted, flow.correction)
        methods[f"aligned_{n}_prior"] = (n, adjusted, 0.55)
    methods["prior"] = (4, 1.25, 0.55)
    return methods


@torch.inference_mode()
def run(number: int, start: int, count: int, batch: int, seed: int) -> None:
    """Use identical native means, crops and texture noise and report paired errors by image."""
    if start < 0 or count < 2 or batch <= 0 or count % batch:
        raise ValueError("Choose at least two training examples and complete batches")
    path = OUTPUT / f"extra_{number:04d}_{start}_{count}_{seed}.json"
    if path.exists():
        raise FileExistsError(path)
    flow = load(number, "model")
    if not isinstance(flow, Transport):
        raise ValueError(number)
    methods = schedules(flow)
    values = {name: [] for name in methods}
    generator = torch.Generator().manual_seed(seed)
    perceptual = _LPIPS(net="vgg").eval().requires_grad_(False)
    for offset in range(start, start + count, batch):
        truth, local, base, noise, shared = batch_inputs(flow, offset, batch, generator)
        for name, settings in methods.items():
            flow.calls, flow.shift, flow.correction = settings
            raw = flow.sample(base, shared, noise)
            pixels = flow.rgb(flow.readout_inputs(local, raw))[:, :, 64:320, 64:320]
            scores = compare(pixels, truth, perceptual)
            values[name].append(scores)
    results = {}
    control = torch.cat(values["trained"]).double()
    for name, rows in values.items():
        scores = torch.cat(rows).double()
        if not torch.isfinite(scores).all() or scores.shape != (count, 5):
            raise ValueError((name, scores))
        metrics = {"schedule": methods[name]}
        for field, x, y in zip(
            ("psnr", "mae", "bias", "gradient", "lpips"), scores.T, control.T, strict=True
        ):
            metrics[field] = dict(
                mean=x.mean().item(),
                delta=(x - y).mean().item(),
                se=(x - y).std().item() / count**0.5,
            )
        results[name] = metrics
        print(
            number,
            name,
            *(f"{metrics[k]['delta']:+.5f}" for k in ("psnr", "mae", "gradient", "lpips")),
            flush=True,
        )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    report = dict(number=number, start=start, count=count, seed=seed, batch=batch, results=results)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--start", type=int, default=576)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3812)
    args = parser.parse_args()
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.set_num_threads(args.threads)
    run(args.run, args.start, args.count, args.batch, args.seed)
