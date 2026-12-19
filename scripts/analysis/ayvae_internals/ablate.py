"""Paired velocity loss and output changes when a residual block, branch or head is removed."""

import argparse
import time
from contextlib import ExitStack

import numpy as np
import torch
from common import Draw, Probe, draw, log, mixed_rows, save
from interventions import (
    ALTERNATIVES,
    PHASE_HEADS,
    PHASE_SET,
    change,
    components,
    decode,
    group_cases,
)

from stdev.pipelines.ayvae.cache import Row
from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.pretrain.config import read_json


def reference(model: AyUpscaler, inputs: tuple) -> tuple[torch.Tensor, list, torch.Tensor]:
    """Cache the inputs of each block for exact suffix replay, return [B,48,H,W] velocity and [B,26] relative update sizes."""
    cache = []
    ratios = []

    def capture(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
        """Store [B,H,W,D] tokens with [B,C] condition or [B,C,h,w] source updates."""
        value = args[0].float()
        update = output.float() - value
        ratios.append((update.square().mean((1, 2, 3)) / value.square().mean((1, 2, 3))).sqrt())
        if len(args) == 2:
            cache.append(args)

    with ExitStack() as stack:
        for block in (*model.source_encoder.blocks, *model.blocks):
            stack.callback(block.register_forward_hook(capture).remove)
        baseline = model(*inputs)
    return baseline, cache, torch.stack(ratios, dim=1)


def replay(model: AyUpscaler, cache: list, layer: int) -> torch.Tensor:
    """Resume cached [B,H,W,D] tokens and [B,C] condition at a zero-based layer for [B,48,H,W] velocity."""
    tokens, condition = cache[layer]
    for index in range(layer, len(model.blocks)):
        tokens = model.blocks[index](tokens, condition)
    shift, scale = model.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
    return model.output(model.output_norm(tokens) * (1 + scale) + shift).permute(0, 3, 1, 2)


def metrics(value: torch.Tensor, baseline: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Three [B,48,H,W] velocities to [B,6] deltas in loss, squared prediction changes (RGB, alpha each), center loss delta and max change."""
    difference = value.float() - baseline
    loss_change = difference * (2 * (baseline - label) + difference)
    energy = difference.square().mean((2, 3))
    per_channel = loss_change.mean((2, 3))
    return torch.stack(
        [
            per_channel[:, :32].mean(1),
            per_channel[:, 32:].mean(1),
            energy[:, :32].mean(1),
            energy[:, 32:].mean(1),
            loss_change[:, :, 8:-8, 8:-8].mean((1, 2, 3)),
            difference.abs().amax((1, 2, 3)),
        ],
        dim=-1,
    )


def batch(
    probe: Probe, rows: list[Row], draws: list[Draw], names: list[str], method: str, check: bool
) -> dict:
    """Run paired interventions with all sigma, noise, source and HFF draws fixed."""
    model = probe.predictor.model
    inputs = tuple(
        torch.cat(items) for items in zip(*(value.inputs for value in draws), strict=True)
    )
    label = torch.cat([value.label for value in draws])
    baseline, cache, ratios = reference(model, inputs)
    baseline = baseline.float()
    noisy, sigma, source, hff, mask = inputs
    linear = (
        noisy.float()
        * ((2 * sigma - 1) / (sigma.square() + (1 - sigma).square()))[:, None, None, None]
    )
    references = torch.stack(
        [(pred - label).square().mean((2, 3)) for pred in (baseline, linear)], dim=1
    )
    if check:
        for name in ("B01.H01", "B12.H09", "B24.H18"):
            with change(model, name, "identity"):
                torch.testing.assert_close(
                    replay(model, cache, int(name[1:3]) - 1).float(), baseline, rtol=0, atol=0
                )
    results = []
    for index, name in enumerate(names):
        if index % 6 == 0:
            torch.cuda.synchronize()
            probe.yield_device()
        with change(model, name, method):
            target, _ = decode(name, method)
            if target.startswith("S"):
                value = model(*inputs)
            else:
                first = min(int(term[1:3]) for term in target.split("+"))
                value = replay(model, cache, first - 1)
            if check and name in ("B01", "B02.H08", "B13.A", "B12.H09", "B24.F", "B24.H18"):
                torch.testing.assert_close(value, model(*inputs), rtol=0, atol=0)
        results.append(metrics(value, baseline, label))
    return dict(
        names=np.array(names),
        rows=np.array([row.digest for row in rows]),
        sources=np.array([row.name for row in rows]),
        variants=np.array([row.variant for row in rows]),
        origins=np.array([item.origin for item in draws]),
        sigma=sigma.cpu().numpy(),
        hff=hff.cpu().numpy(),
        mask=mask.cpu().numpy(),
        ratios=ratios.cpu().numpy(),
        references=references.cpu().numpy(),
        results=torch.stack(results, dim=1).cpu().numpy(),
    )


def routing_cases(probe: Probe) -> list[str]:
    """Test whether almost uniform weights can be replaced with exact masked averages."""
    attention = np.load(probe.output.parent / "h20_ema" / "attention_main.npz")
    entropy = attention["metrics"][..., list(attention["scalar_names"]).index("entropy")].mean(0)
    near = [
        f"B{layer + 1:02d}.H{head + 1:02d}"
        for layer, head in zip(*np.where(entropy > 0.99), strict=True)
    ]
    controls = ["B08.H14", "B08.H11", "B12.H07", "B19.H13", "B03.H16", "B03.H17"]
    cases = [
        f"{method}/{name}"
        for method in ("zero", "uniform", "mean", "shift")
        for name in near + controls
    ]
    cases += ["B03.H16+B03.H17"]
    cases += [
        f"{method}/{name}"
        for method in ("zero", "uniform", "mean")
        for name in ("B23.H*", "B24.H*", "B23.H*+B24.H*")
    ]
    assert len(cases) == len(set(cases))
    return cases


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    mode = arguments.mode
    rows = mixed_rows()
    names = components(probe.predictor.model)
    if mode in ("main", "smoke"):
        start, count, size, step, method = 0, 64, 32, 8, "zero"
        if mode == "smoke":
            count = 8
            names = names[:9] + ["B02.H08", "B12.H09", "B13.A", "B24.F", "B24.H18"]
    elif mode in ("full", "opposite"):
        start, count, size, step, method = 256, 128, None, 1, "zero"
    elif mode == "phase":
        start, count, size, step, method = 448, 64, None, 1, "zero"
        selected = (*PHASE_HEADS, "B08.H11", "B09.H17", "B12.H07", PHASE_SET)
        names = [f"{how}/{name}" for how in ("zero", *ALTERNATIVES) for name in selected]
    elif mode == "routing":
        start, count, size, step, method = 384, 64, None, 1, "zero"
        names = routing_cases(probe)
    elif mode == "groups":
        start, count, size, step, method = 608, 128, None, 1, "zero"
        names = group_cases(probe.output)
    elif mode in ("confirm", "mean", "shift"):
        start, count, size, step = 608, 128, None, 1
        method = "zero" if mode == "confirm" else mode
        selection = read_json(probe.output.parent / "h20_ema" / "selection.json")
        key = "raw" if arguments.weights == "raw" else ("heads" if mode == "confirm" else "mean")
        heads = selection[key]
        if mode == "confirm" and arguments.weights == "ema":
            assert [name for name in names if ".H" in name] == heads
        else:
            names = (
                [name for name in names if "." not in name] if mode == "confirm" else []
            ) + heads
    else:
        raise ValueError(mode)
    count = arguments.count or count
    assert count % step == 0 and start + count <= len(rows)
    for offset in range(0, count, step):
        path = probe.output / mode / f"batch_{start + offset:04d}.npz"
        if path.exists():
            with np.load(path) as previous:
                np.testing.assert_array_equal(previous["names"], names)
            continue
        probe.yield_device()
        chunk = rows[start + offset : start + offset + step]
        draws = [draw(probe, row, size) for row in chunk]
        if size is None:
            which = int(mode == "opposite")
            keep = slice(which, which + 1)
            draws = [
                Draw(
                    tuple(tensor[keep] for tensor in value.inputs), value.label[keep], value.origin
                )
                for value in draws
            ]
            if chunk[0].tokens > 32000:
                torch.cuda.empty_cache()
        began = time.perf_counter()
        result = batch(probe, chunk, draws, names, method, offset == 0)
        save(path, **result, sizes=np.array([(row.height, row.width) for row in chunk]))
        log(
            mode,
            offset + step,
            "of",
            count,
            len(names),
            "interventions, MSE",
            round(float(result["references"][:, 0].mean()), 6),
            "elapsed",
            round(time.perf_counter() - began, 2),
            "peak GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 3),
        )
