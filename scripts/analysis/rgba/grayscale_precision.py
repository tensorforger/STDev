"""Separate byte-scale opacity leakage from rounding in the last grayscale convolution."""

import argparse
import json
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
from width import digest

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "grayscale_precision"


class Heads(nn.Module):
    """Retain the original RGB head and compute its average with one unrounded FP32 convolution."""

    def __init__(self, layer: nn.Conv2d) -> None:
        super().__init__()
        assert (
            layer.out_channels == 3
            and layer.kernel_size == (3, 3)
            and layer.padding_mode == "zeros"
        )
        self.mean = nn.Conv2d(layer.in_channels, 1, 3, padding=1)
        self.mean.weight.copy_(layer.weight.mean(0, keepdim=True))
        self.mean.bias.copy_(layer.bias.mean(0, keepdim=True))
        self.original = layer.bfloat16()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B,D,H,W] features to [B,2,H,W] signed opacity from rounded and FP32 heads."""
        return torch.cat([self.original(x).float().mean(1, keepdim=True), self.mean(x.float())], 1)


def predictions(model: nn.Module, opacity: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] opacity in unit range to two unclamped [B,2,H,W] head predictions."""
    code = model.alpha.encode((2 * opacity - 1).bfloat16())[0]
    return (
        model.alpha.reconstruct(code.bfloat16().contiguous(memory_format=torch.channels_last)) + 1
    ) * 0.5


@torch.inference_mode()
def measure(name: str, smoke: bool) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    assert config.SPLIT and config.FROZEN and config.ENCODER_FLOW == config.DECODER_FLOW == "none"
    parent = folder(name)
    baseline = json.loads((parent / "metrics.json").read_text())
    weights = experiment.directory() / "checkpoints" / "model.pt"
    assert baseline["settings"]["weights"] == digest(weights)
    file = OUT / (name + ".json")
    if not smoke and file.exists():
        assert json.loads(file.read_text())["settings"] == baseline["settings"]
        return
    model = experiment.load(device="cpu", dtype=torch.float32)
    head = model.alpha.decoder.conv_out
    model.alpha.decoder.conv_out = nn.Identity()
    model.to(dtype=torch.bfloat16)
    model.alpha.decoder.conv_out = Heads(head)
    model.to(device="cuda", memory_format=torch.channels_last)
    fields = (
        torch.tensor([0.0, 1.0], device="cuda")
        .view(2, 1, 1, 1)
        .expand(2, 1, 256, 256)
        .repeat(suite.BATCH // 2, 1, 1, 1)
    )
    constants = predictions(model, fields)
    lo, hi = constants[:2, :, 64:-64, 64:-64].mean((2, 3))
    assert lo.abs().max() < 0.05 and (1 - hi).abs().max() < 0.05
    report = dict(
        settings=baseline["settings"], low=(lo * 255).tolist(), high=(hi * 255).tolist(), modes={}
    )
    print(name, "constant zero and one in alpha bytes", report["low"], report["high"], flush=True)
    truth, rows = suite.data()
    recorded = np.load(parent / "roundtrips.npy", mmap_mode="r")
    axis = np.load(suite.AXIS, mmap_mode="r")
    target = torch.load(suite.FEATURES, map_location="cpu", weights_only=True)
    assert target["sha256"] == suite.DIGEST == baseline["settings"]["transparent"]
    net = suite.network("cuda")
    modes = ("original", "head", "endpoints", "both")
    images = []
    end = suite.BATCH if smoke else len(truth)
    for start in range(0, end, suite.BATCH):
        ids = np.arange(start, min(start + suite.BATCH, end))
        reference = suite.to_device(truth[ids])
        output = predictions(model, reference[:, 3:])
        fixed = (output - lo[None, :, None, None]) / (hi - lo)[None, :, None, None]
        data = torch.cat((output, fixed), 1).clamp(0, 1).mul(255).round().byte().cpu()
        np.testing.assert_array_equal(data[:, 0].numpy(), recorded[ids, ..., 3])
        images.append(data)
    result = torch.cat(images)
    for index, key in enumerate(modes):
        activations = []
        metrics = []
        faint = torch.zeros(3, dtype=torch.float64, device="cuda")
        for start in range(0, end, suite.BATCH):
            ids = np.arange(start, min(start + suite.BATCH, end))
            reference = suite.to_device(truth[ids])
            recovered = suite.to_device(recorded[ids])
            recovered[:, 3] = result[start : start + suite.BATCH, index].float().cuda() / 255
            metrics.append(suite.alpha_metrics(reference, recovered))
            if start < suite.COUNT * 2:
                render = suite.blend(recovered, suite.background(ids, axis))
                activations.append(suite.inception(net, render).cpu())
                a = reference[:, 3:]
                valid = (-torch.nn.functional.max_pool2d(-a, 9, 1, 4) > 0) & (
                    torch.nn.functional.max_pool2d(a, 9, 1, 4) < 4.5 / 255
                )
                faint += torch.stack(
                    [
                        valid.sum(),
                        (valid & (recovered[:, 3:] == 0)).sum(),
                        (valid * (recovered[:, 3:] - a).abs() * 255).sum(),
                    ]
                )
        matrix = torch.cat(activations)
        if key == "original":
            np.testing.assert_array_equal(
                matrix.numpy(),
                np.load(parent / "render_features.npy", mmap_mode="r")[: len(matrix)],
            )
        if smoke:
            continue
        scalars = {k: torch.cat([part[k] for part in metrics]).cpu() for k in metrics[0]}
        native = suite.reduce_metrics(scalars, np.arange(suite.COUNT))
        aim = suite.reduce_metrics(
            scalars, np.array([i for i, row in enumerate(rows) if row["kind"] == "aim_transparent"])
        )
        score = suite.fid(target["features"], matrix)
        assert faint[0] == 21348
        if key == "original":
            expected = baseline["rgba"]["metrics"]["native"]
            assert abs(score - expected["composite_patch_fid"]) < 1e-5
            assert abs(native["alpha_mae"] - expected["alpha_mae"]) < 1e-6
        report["modes"][key] = dict(
            fid=score,
            native=native,
            aim=aim,
            erased=float(faint[1] / faint[0]),
            faint_mae_bytes=float(faint[2] / faint[0]),
        )
        print(
            name,
            key,
            *[
                round(v, 6)
                for v in (
                    score,
                    native["alpha_mae"],
                    native["edge_mae"],
                    aim["alpha_mae"],
                    report["modes"][key]["erased"],
                    report["modes"][key]["faint_mae_bytes"],
                )
            ],
            flush=True,
        )
    if not smoke:
        OUT.mkdir(exist_ok=True, parents=True)
        file.write_text(json.dumps(report, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        measure(name, args.smoke)


if __name__ == "__main__":
    main()
