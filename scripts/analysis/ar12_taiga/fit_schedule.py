"""Compress a four-call decoder's trajectory to two evaluations on aligned training codes."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY
from stdev.pipelines.flux2.model import shift_sigmas
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_readout import compare, load, pairs

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "schedule"
SHIFTS = (1 / 3, 0.5, 2 / 3, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)


def batch_inputs(
    flow: Transport, start: int, batch: int, random: torch.Generator
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Training RGB and native means for the 256² center with 64 surrounding pixels.

    Returns signed RGB [B,3,256,256], normalized native crop [B,C,384/s,384/s],
    standardized base and noise [B,32,48,48], and source conditioning [B,D,48,48].
    """
    truth, _, frame, _ = pairs(flow.source, start, batch, torch.device("cpu"))
    section = slice(320 // flow.stride, 704 // flow.stride)
    local = frame[:, :, section, section].contiguous(memory_format=torch.channels_last)
    base = flow.base(frame)[:, :, 40:88, 40:88].contiguous(memory_format=torch.channels_last)
    context = flow.context(frame)[:, :, 20:44, 20:44].contiguous(memory_format=torch.channels_last)
    noise = torch.randn(batch, 32, 48, 48, generator=random) * flow.noise
    return truth, local, base, noise, flow.guidance(context)


def coefficients(
    flow: Transport, base: Tensor, noise: Tensor, shared: Tensor, verify: bool = False
) -> Tensor:
    """Reduce each two-call schedule to one linear regression against a paired four-call path.

    args:
        base: [B,32,48,48] normalized baseline
        noise: [B,32,48,48] initial noise
        shared: [B,D,48,48] conditioning from full native means
    returns:
        [S,3] mean squared intercept residual, cross product and mean squared direction
    """
    if flow.calls != 4:
        raise ValueError("Calibrate a four-call parent")
    teacher = flow.sample(base, shared, noise)
    scale = flow.scale.float()
    initial = {}
    target = (teacher - flow.center.float()) / scale - base.float()
    section = (slice(None), slice(None), slice(8, 40), slice(8, 40))
    terms = []
    for shift in SHIFTS:
        timeline = shift_sigmas(torch.linspace(1, 0, 3), shift)
        endpoint = timeline[0].item()
        if endpoint not in initial:
            initial[endpoint] = flow.velocity(noise, timeline[0].expand(len(noise)), base, shared)
        first = initial[endpoint]
        one = noise - timeline[0] * first
        residual = target - one * flow.std.float()
        difference = residual[section].double()
        step = timeline.diff()
        state = noise + step[0] * first
        second = flow.velocity(state, timeline[1].expand(len(noise)), base, shared)
        direction = (first - second) * flow.std.float()
        if verify:
            calls, previous = flow.calls, flow.shift
            flow.calls, flow.shift = 2, shift
            actual = flow.sample(base, shared, noise)
            flow.calls, flow.shift = calls, previous
            weight = -step[1] * (1 + flow.correction * step[1] / step[0])
            fit = base.float() + one * flow.std.float() + weight * direction
            torch.testing.assert_close(
                actual,
                fit * scale + flow.center.float(),
                atol=1e-5,
                rtol=1e-5,
                msg=lambda message: f"Shift {shift}, endpoint {endpoint}\n{message}",
            )
        x = direction[section].double()
        terms.append(
            torch.stack([difference.square().mean(), (x * difference).mean(), x.square().mean()])
        )
    return torch.stack(terms)


def solve(moments: Tensor, original: float) -> list[dict]:
    """Fit a last-step correction to [S,3] mean squared error coefficients with shared velocities."""
    rows = []
    for shift, (intercept, cross, power) in zip(SHIFTS, moments.tolist(), strict=True):
        middle = shift / (1 + shift)
        weight = cross / power
        correction = (weight / middle - 1) / shift
        old = middle * (1 + original * shift)
        rows.append(
            dict(
                shift=shift,
                correction=correction,
                last_weight=weight,
                rms=math.sqrt(max(0, intercept - cross * weight)),
                prior_rms=math.sqrt(max(0, intercept - 2 * cross * old + power * old**2)),
            )
        )
    return rows


def aligned_steps(flow: Transport) -> dict[str, tuple[int, float, float]]:
    """Preserve the last strictly positive timestep of a flow trained at four calls."""
    if flow.calls != 4:
        raise ValueError("Expected a four-call reference")
    schemes = {"four": (4, flow.shift, flow.correction)}
    final_time = flow.shift / (flow.shift + 3)
    for count in (3, 5, 6, 8):
        shifted = flow.shift * (count - 1) / 3
        times = shift_sigmas(torch.linspace(1, 0, count + 1), shifted)
        if abs(times[-2].item() - final_time) > 1e-6:
            raise ValueError(times)
        schemes[f"original_{count}"] = (count, flow.shift, flow.correction)
        schemes[f"aligned_{count}"] = (count, shifted, flow.correction)
    return schemes


@torch.inference_mode()
def run(
    number: int,
    count: int,
    check: int,
    start: int,
    batch: int,
    seed: int,
    align_final: bool = False,
) -> None:
    """Estimate on one training slice and verify RGB on a disjoint slice with matched noise."""
    if min(count, check, batch) < 1 or count % batch or check % batch:
        raise ValueError("Use whole fit and check batches")
    flow = load(number, "model")
    if not isinstance(flow, Transport) or flow.calls != 4:
        raise ValueError("Use a four-call flow")
    random = torch.Generator().manual_seed(seed)
    if align_final:
        for _ in range(count // batch):
            torch.randn(batch, 32, 48, 48, generator=random)
        schedules = aligned_steps(flow)
        solutions = []
    else:
        fits = []
        for offset in range(start, start + count, batch):
            _, _, base, noise, shared = batch_inputs(flow, offset, batch, random)
            fits.append(coefficients(flow, base, noise, shared, verify=offset == start))
        solutions = solve(torch.stack(fits).mean(0), flow.correction)
        optimum = min(solutions, key=lambda row: row["rms"])
        fixed = next(row for row in solutions if row["shift"] == flow.shift)
        print("Original", fixed, "Best", optimum, flush=True)
        schedules = {
            "one": (1, flow.shift, flow.correction),
            "two": (2, flow.shift, flow.correction),
            "fixed": (2, flow.shift, fixed["correction"]),
            "fit": (2, optimum["shift"], optimum["correction"]),
            "four": (4, flow.shift, flow.correction),
            "six": (6, flow.shift, flow.correction),
            "eight": (8, flow.shift, flow.correction),
        }
    distance = _LPIPS(net="vgg").eval().requires_grad_(False)
    results = defaultdict(list)
    for offset in range(start + count, start + count + check, batch):
        truth, local, base, noise, shared = batch_inputs(flow, offset, batch, random)
        rendered = {}
        for name, settings in schedules.items():
            if settings not in rendered:
                flow.calls, flow.shift, flow.correction = settings
                raw = flow.sample(base, shared, noise)
                rgb = flow.rgb(flow.readout_inputs(local, raw))[:, :, 64:320, 64:320]
                rendered[settings] = (rgb.float().clamp(-1, 1), raw[:, :, 8:40, 8:40])
        teacher, reference = rendered[schedules["four"]]
        for name, settings in schedules.items():
            values, raw = rendered[settings]
            scores = compare(values, truth, distance)
            rgb = (values - teacher).square().mean((1, 2, 3)) * 127.5**2
            delta = ((raw - reference) / flow.scale.float()).square().mean((1, 2, 3))
            results[name].append(torch.cat([scores, rgb[:, None], delta[:, None]], 1))
    report = {}
    for name, items in results.items():
        array = torch.cat(items, 0).double()
        if len(array) != check or not torch.isfinite(array).all():
            raise ValueError((name, array))
        averages = array.mean(0)
        averages[-2:] = averages[-2:].sqrt()
        keys = ["psnr", "mae", "bias", "gradient", "lpips", "rgb_to_four", "latent_to_four"]
        score = dict(zip(keys, averages.tolist(), strict=True))
        report[name] = dict(schedule=schedules[name], **score)
        if align_final and name.startswith("aligned_") and check > 1:
            data = torch.cat(results[name.replace("aligned_", "original_")], 0).double()
            difference = array - data
            report[name]["paired"] = {
                label: dict(delta=change.mean().item(), se=change.std().item() / math.sqrt(check))
                for label, change in zip(keys[:5], difference[:, :5].unbind(1), strict=True)
            }
        print(number, name, *(f"{v:.5f}" for v in score.values()), flush=True)
    record = dict(
        number=number,
        count=count,
        check=check,
        start=start,
        batch=batch,
        seed=seed,
        solutions=solutions,
        results=report,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prefix = "aligned_" if align_final else ""
    path = OUTPUT / f"{prefix}{number:04d}_{start}_{count}_{check}_{seed}.json"
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--check", type=int, default=32)
    parser.add_argument("--start", type=int, default=448)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--seed", type=int, default=14173)
    parser.add_argument(
        "--align-final",
        action="store_true",
        help="Match the last predictor time when changing call count",
    )
    args = parser.parse_args()
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.set_num_threads(args.threads)
    run(args.run, args.count, args.check, args.start, args.batch, args.seed, args.align_final)


if __name__ == "__main__":
    main()
