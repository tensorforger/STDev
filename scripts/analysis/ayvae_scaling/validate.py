"""Evaluate a fixed paired bank of logit-normal flow tasks at each saved time."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.pipelines.ayvae.cache import Row, read, read_rows, standardized
from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.scaling import DATA, ROOT, config


def inputs(rows: list[Row], stats: dict[str, torch.Tensor], seed: int) -> list:
    """Prepare [2,48,H,W] flow pairs at opposite normal quantiles, [2] HFF and [2] masks."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = []
    for row in rows:
        source, clean, hff = standardized(read(row), stats)
        normal = torch.randn(1, device="cuda", generator=generator)
        sigma = torch.cat([normal, -normal]).sigmoid()
        noise = torch.randn((2, *clean.shape[1:]), device="cuda", generator=generator)
        noisy = clean.lerp(noise, sigma[:, None, None, None])
        mask = torch.rand(2, device="cuda", generator=generator) > 0.1
        values.append(
            (
                (
                    noisy.bfloat16(),
                    sigma,
                    source.bfloat16().expand(2, -1, -1, -1),
                    hff.expand(2),
                    mask,
                ),
                (noise - clean),
            )
        )
    return values


def score(model: AyUpscaler | None, values: list) -> np.ndarray:
    """Per-image velocity MSE for RGB and opacity, averaged over paired draws."""
    scores = []
    for arguments, label in values:
        if model is None:
            noisy, sigma = arguments[:2]
            weight = (2 * sigma - 1) / (sigma.square() + (1 - sigma).square())
            prediction = noisy.float() * weight[:, None, None, None]
        else:
            prediction = model(*arguments)
        errors = (prediction.float() - label.float()).square().mean((0, 2, 3))
        scores.append(torch.stack([errors[:32].mean(), errors[32:].mean()]))
    return torch.stack(scores).cpu().numpy()


def evaluate(
    model: AyUpscaler,
    root: Path,
    rows: list[Row],
    stats: dict[str, torch.Tensor],
    destinations: list[tuple[str, Path | None]],
    seed: int,
) -> None:
    results = {key: [] for key, _ in destinations}
    for start in range(0, len(rows), 512):
        values = inputs(rows[start : start + 512], stats, seed + start)
        for key, checkpoint in destinations:
            if checkpoint is not None:
                if key.endswith("ema"):
                    state = torch.load(
                        checkpoint, map_location="cpu", weights_only=True, mmap=True
                    )["ema"]
                else:
                    state = load_file(checkpoint)
                model.load_state_dict(state)
                del state
            scores = score(model if checkpoint is not None else None, values)
            if not np.isfinite(scores).all():
                raise RuntimeError(key)
            results[key].append(scores)
            print(start, key, scores.mean(0), flush=True)
        del values
    weights = np.array([row.tokens for row in rows])
    for key, parts in results.items():
        scores = np.concatenate(parts)
        np.save(root / f"{key}.npy", scores)
        print(
            key, "weighted", np.average(scores @ np.array([2, 1]) / 3, weights=weights), flush=True
        )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rank", type=int)
    parser.add_argument("--smoke", type=Path)
    args = parser.parse_args()
    if args.smoke:
        stats = load_file(args.smoke.parent.parent / "test.safetensors", device="cuda")
        rows = read_rows(DATA / "records_0.jsonl")[::8]
        model = (
            AyUpscaler(config(args.rank))
            .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
            .eval()
        )
        evaluate(
            model,
            args.smoke,
            rows,
            stats,
            [("linear", None), ("smoke_ema", args.smoke / "state.pt")],
            101,
        )
        return
    stats = load_file(DATA / "stats.safetensors", device="cuda")
    validation = read_rows(DATA / "validation.jsonl")[128 * args.rank : 128 * (args.rank + 1)]
    test = read_rows(DATA / "test.jsonl")[256 * args.rank : 256 * (args.rank + 1)]
    assert len(test) == 256 and len(validation) == 128
    for index in reversed(range(8)):
        root = ROOT / str(index)
        output = root / "scores" / str(args.rank)
        output.mkdir(parents=True, exist_ok=True)
        model = (
            AyUpscaler(config(index))
            .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
            .eval()
        )
        history = [json.loads(line) for line in (root / "curve.jsonl").read_text().splitlines()]
        times = sorted({row["snapshot"] for row in history if "snapshot" in row})
        assert times[-1] == 3600
        print("model", index, flush=True)
        stages = [("linear", None)] + [
            (f"val_{at}", root / f"raw_{at}.safetensors") for at in times
        ]
        evaluate(model, output, validation, stats, stages, 101 + args.rank)
        evaluate(
            model,
            output,
            test,
            stats,
            [
                ("test_linear", None),
                ("test_raw", root / "raw_3600.safetensors"),
                ("test_ema", root / "state.pt"),
            ],
            991 + args.rank,
        )
        del model


def combine() -> None:
    """Reassemble contiguous image partitions so weights match the fixed manifest."""
    for index in range(8):
        root = ROOT / str(index)
        for path in (root / "scores" / "0").glob("*.npy"):
            scores = np.concatenate(
                [np.load(root / "scores" / str(i) / path.name) for i in range(8)]
            )
            assert scores.shape == ((2048 if path.name.startswith("test_") else 1024), 2)
            np.save(root / path.name, scores)


if __name__ == "__main__":
    main()
