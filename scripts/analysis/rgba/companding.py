"""Evaluate smooth, invertible opacity transforms with independent pretrained encoders and decoders."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(PHASE))
import transparent as suite
from compare import folder
from grayscale import describe
from robustness import CATEGORIES, corpus, pixels
from width import digest

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "companding"
MODES = ["plain", "sine", "shoulder_125", "shoulder_03125"]


def transform(x: torch.Tensor, mode: str, inverse: bool) -> torch.Tensor:
    """Map signed [N,1,H,W] source opacity to the grayscale model scale or back."""
    if mode == "plain":
        return x
    y = x.float().clamp(-1, 1)
    if mode == "sine":
        return torch.sin(y * (math.pi / 2)) if inverse else y.asin() * (2 / math.pi)
    b = {"shoulder_125": 0.125, "shoulder_03125": 0.03125}[mode]
    if inverse:
        edge = y.sign() * (1 - (1 - y.abs()).square() / (4 * b * (1 - b)))
        return torch.where(y.abs() <= 1 - 2 * b, y / (1 - b), edge)
    edge = y.sign() * (1 - 2 * (b * (1 - b) * (1 - y.abs())).sqrt())
    return torch.where(y.abs() <= (1 - 2 * b) / (1 - b), y * (1 - b), edge)


def check() -> None:
    x = torch.linspace(-1, 1, 100001)
    for mode in MODES:
        mapped = transform(x, mode, False)
        restored = transform(mapped, mode, True)
        assert mapped.diff().min() >= 0 and mapped[0] == -1 and mapped[-1] == 1
        torch.testing.assert_close(x, restored, rtol=0, atol=5e-7)
        byte = torch.arange(256, dtype=torch.float32)
        bf16 = transform((byte / 127.5 - 1).bfloat16(), mode, False).bfloat16()
        assert bf16.float().unique().numel() == len(byte)
        returned = (transform(bf16, mode, True).float() + 1) * 127.5
        torch.testing.assert_close(byte, returned.round(), atol=0, rtol=0)


def predict(model: nn.Module, alpha: torch.Tensor, mode: str) -> torch.Tensor:
    """Predict unclamped [N,1,H,W] opacity from unit input with a fixed, paired transform."""
    dtype = next(model.parameters()).dtype
    start = (2 * alpha - 1).to(dtype)
    gray = transform(start, mode, False).to(dtype)
    means = model.alpha.encode(gray)[0]
    z = means.to(dtype).contiguous(memory_format=torch.channels_last)
    signed = model.alpha.decode(z)
    return (transform(signed, mode, True) + 1) * 0.5


@torch.inference_mode()
def small(model: nn.Module, record: dict) -> None:
    _, held, groups = corpus(False)
    ids = np.concatenate([np.flatnonzero(groups == key)[:6] for key in CATEGORIES])
    truth = pixels(held[ids], "cpu")[:, 3:]
    record["ids"] = ids.tolist()
    for mode in MODES:
        prediction = torch.cat([predict(model, x, mode) for x in truth.split(3)])
        item = describe(truth, prediction, groups[ids])
        record["results"][mode] = item
        print(
            record["name"],
            mode,
            *(
                round(v, 6)
                for v in (
                    item["native"]["mae"],
                    item["native"]["edge"],
                    item["strokes"]["thin_dice"],
                    item["aim_transparent"]["mae"],
                    item["photo"]["mae"],
                )
            ),
            flush=True,
        )


@torch.inference_mode()
def complete(model: nn.Module, record: dict, smoke: bool) -> None:
    name = record["name"]
    base = folder(name)
    existing = json.loads((base / "metrics.json").read_text())
    assert existing["settings"]["weights"] == record["weights"]
    ground, rows = suite.data()
    labels = np.array([row["kind"] for row in rows])
    source = np.load(base / "roundtrips.npy", mmap_mode="r")
    axis = np.load(suite.AXIS, mmap_mode="r")
    y = torch.load(suite.FEATURES, map_location="cpu", weights_only=True)
    assert y["sha256"] == suite.DIGEST == existing["settings"]["transparent"]
    net = suite.network("cuda")
    for mode in MODES:
        features = []
        results = []
        low = torch.zeros(3, device="cuda", dtype=torch.float64)
        length = suite.BATCH if smoke else len(ground)
        for start in range(0, length, suite.BATCH):
            idx = np.arange(start, min(start + suite.BATCH, length))
            truth = suite.to_device(ground[idx])
            rec = suite.to_device(source[idx])
            predicted = predict(model, truth[:, 3:], mode).clamp(0, 1).mul(255).round() / 255
            if mode == "plain":
                torch.testing.assert_close(rec[:, 3:], predicted, atol=0, rtol=0)
            rec[:, 3:] = predicted
            results.append(suite.alpha_metrics(truth, rec))
            if start < suite.COUNT * 2:
                render = suite.blend(rec, suite.background(idx, axis))
                features.append(suite.inception(net, render).cpu())
                a = truth[:, 3:]
                valid = (-torch.nn.functional.max_pool2d(-a, 9, 1, 4) > 0) & (
                    torch.nn.functional.max_pool2d(a, 9, 1, 4) < 4.5 / 255
                )
                low += torch.stack(
                    [
                        valid.sum(),
                        (valid & (predicted == 0)).sum(),
                        (valid * (predicted - a).abs() * 255).sum(),
                    ]
                )
        matrix = torch.cat(features)
        if mode == "plain":
            np.testing.assert_array_equal(
                matrix.numpy(), np.load(base / "render_features.npy", mmap_mode="r")[: len(matrix)]
            )
        if smoke:
            continue
        scalars = {k: torch.cat([part[k] for part in results]).cpu() for k in results[0]}
        native = suite.reduce_metrics(scalars, np.arange(suite.COUNT))
        aim = suite.reduce_metrics(scalars, np.flatnonzero(labels == "aim_transparent"))
        fid = suite.fid(y["features"], matrix)
        assert low[0] == 21348
        if mode == "plain":
            baseline = existing["rgba"]["metrics"]["native"]
            assert abs(fid - baseline["composite_patch_fid"]) < 1e-5
            assert abs(native["alpha_mae"] - baseline["alpha_mae"]) < 1e-6
        record["results"][mode] = dict(
            fid=fid,
            native=native,
            aim=aim,
            erased=float(low[1] / low[0]),
            faint_mae_bytes=float(low[2] / low[0]),
        )
        print(
            name,
            mode,
            *(
                round(t, 6)
                for t in (
                    fid,
                    native["alpha_mae"],
                    native["edge_mae"],
                    aim["alpha_mae"],
                    float(low[1] / low[0]),
                    float(low[2] / low[0]),
                )
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5 if args.gpu else 10)
    check()
    OUT.mkdir(exist_ok=True, parents=True)
    for name in args.names:
        assert re.fullmatch(r"[0-9]{4}", name)
        run = load_run(PHASE / "runs" / f"run_{name}.py")
        config = sys.modules[type(run).__module__]
        assert config.SPLIT and config.ENCODER_FLOW == config.DECODER_FLOW == "none"
        weights = digest(run.directory() / "checkpoints" / "model.pt")
        output = OUT / (name + ("-full" if args.gpu else "-subset") + ".json")
        if output.exists() and not args.smoke:
            record = json.loads(output.read_text())
            assert record["weights"] == weights and list(record["results"]) == MODES
            continue
        record = dict(
            name=name, weights=weights, full=args.gpu, results={}, hff=None, sampler="mean"
        )
        if args.gpu:
            complete(run.load(), record, args.smoke)
        else:
            small(run.load(device="cpu", dtype=torch.float32), record)
        if not args.smoke:
            output.write_text(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
