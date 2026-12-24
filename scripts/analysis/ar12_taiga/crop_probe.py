"""Measure the training discrepancy induced by the four artificial edges of a central crop."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.transport import Transport

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
sys.path.insert(0, str(Path(__file__).parent))
from gradient_probe import OUTPUT as GRADIENTS
from gradient_probe import pairs
from teaching_v1 import render

OUTPUT = GRADIENTS.parent / "crop_probe"


def render_region(model: nn.Module, frame: Tensor, noise: Tensor, margin: int) -> Tensor:
    """Render centered local inputs with shared full-frame context and a matched noise draw.

    args:
        frame: normalized [B,C,h,w] native means for a 1024² training image
        noise: pre-scaled draw [B,32,64,64] spanning the central 512² region
        margin: context in pixels at each edge of the 256² target region
    returns:
        signed central prediction [B,3,256,256] as float32
    """
    stride = model.stride
    start = 384 - margin
    region = slice(start // stride, (640 + margin) // stride)
    local = frame[:, :, region, region].contiguous(memory_format=torch.channels_last)
    if isinstance(model, Transport):
        section = slice(start // 16, (640 + margin) // 16)
        field = model.context(frame)[:, :, section, section].contiguous(
            memory_format=torch.channels_last
        )
        cells = slice(start // 8, (640 + margin) // 8)
        aligned = model.base(frame)[:, :, cells, cells].contiguous(
            memory_format=torch.channels_last
        )
        selected = slice(16 - margin // 8, 48 + margin // 8)
        sample = model.sample(
            aligned, model.guidance(field), noise[:, :, selected, selected].contiguous()
        )
        prediction = model.rgb(model.readout_inputs(local, sample)).float()
    elif isinstance(model, Bridge):
        section = slice(start // 16, (640 + margin) // 16)
        field = model.condition(frame)[:, :, section, section].contiguous(
            memory_format=torch.channels_last
        )
        selected = slice(16 - margin // 8, 48 + margin // 8)
        prediction = model.predict(
            local, field, noise[:, :, selected, selected].contiguous()
        ).float()
    else:
        origins = torch.full((len(frame), 2), start, dtype=torch.long)
        prediction = render(model, local, frame, origins)
    return prediction[:, :, margin : margin + 256, margin : margin + 256]


def squared_errors(truth: Tensor, crops: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    """Signed [B,3,256,256] training RGB and matched predictions to a [5,256,256] error map."""
    local, extended, wide = crops
    delta = torch.stack(
        (local - truth, extended - truth, wide - truth, local - wide, extended - wide)
    )
    return delta.square().mean((1, 2)).double() * 127.5**2


@torch.inference_mode()
def probe(number: int, count: int, batch: int, start: int) -> None:
    """Keep window phase, noise, source, origin, model and full-frame context fixed."""
    trial = load_run(PHASE / "runs" / f"run_{number:04d}.py")
    plan = trial.plan
    model = plan.build(False)
    model.load_state_dict(
        load_file(plan.output() / "checkpoints" / "model.safetensors"), strict=True
    )
    model.eval().requires_grad_(False).to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    errors = []
    generator = torch.Generator().manual_seed(81814)
    for index in range(start, start + count, batch):
        image, _, frame, _ = pairs(plan.source, index, batch, torch.device("cpu"))
        noise = torch.randn(batch, 32, 64, 64, generator=generator) * getattr(model, "noise", 1.0)
        predictions = tuple(render_region(model, frame, noise, margin) for margin in (0, 64, 128))
        errors.append(squared_errors(image, predictions))
    mean = torch.stack(errors, 0).mean(0)
    coordinate = torch.arange(256)
    distance = torch.minimum(coordinate, 255 - coordinate)
    border = torch.minimum(distance[None, :], distance[:, None])
    overall = mean.mean((1, 2))
    regions = []
    for low, high in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (0, 16), (0, 128)):
        mask = (low <= border) & (border < high)
        values = mean[:, mask]
        a, b, c, d, e = values.mean(1).sqrt().tolist()
        regions.append(
            dict(
                start=low,
                stop=high,
                area=mask.float().mean().item(),
                local=a,
                extended=b,
                wide=c,
                local_change=d,
                extended_change=e,
                share_of_local_error=values[0].sum().item() / mean[0].sum().item(),
                share_of_discrepancy=values[3].sum().item() / mean[3].sum().item(),
            )
        )
    summary = dict(
        run=number,
        count=count,
        start=start,
        seed=81814,
        checkpoint="model",
        margins=[0, 64, 128],
        batch=batch,
        crop_penalty_db=10 * (overall[0] / overall[2]).log10().item(),
        regions=regions,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / f"{number:04d}_{count}_{start}.json").open("x") as stream:
        stream.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        number,
        round(summary["crop_penalty_db"], 3),
        *[
            round(v, 3)
            for v in (
                regions[-2]["share_of_local_error"],
                regions[-2]["share_of_discrepancy"],
                regions[-1]["local_change"],
                regions[-1]["extended_change"],
            )
        ],
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=int)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--start", type=int, default=384)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.count <= 0 or args.batch <= 0 or args.count % args.batch:
        raise ValueError((args.count, args.batch))
    torch.set_num_threads(args.threads)
    for number in args.runs:
        probe(number, args.count, args.batch, args.start)


if __name__ == "__main__":
    main()
