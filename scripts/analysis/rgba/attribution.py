"""Identify the source of composite FID changes by replaying the recorded byte outputs."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
import transparent as suite
from compare import folder

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "attribution"
CASES = (
    "recorded",
    "true_alpha",
    "true_color",
    "ar09_color",
    "true_edges",
    "true_empty",
    "remove_one",
    "margin4",
)


def altered(
    case: str, target: torch.Tensor, decoded: torch.Tensor, old: torch.Tensor
) -> torch.Tensor:
    """[B,4,H,W] rounded RGBA in [0,1] to controlled substitutions with unchanged dimensions."""
    a = decoded[:, 3:]
    source = target[:, 3:]
    if case == "recorded":
        return decoded
    if case == "true_alpha":
        return torch.cat([decoded[:, :3], source], 1)
    if case == "true_color":
        return torch.cat([target[:, :3], a], 1)
    if case == "ar09_color":
        return torch.cat([old[:, :3], a], 1)
    if case == "true_edges":
        opacity = torch.where(suite.zones(source)["edge"], source, a)
    elif case == "true_empty":
        opacity = torch.where(source == 0, 0.0, a)
    elif case == "remove_one":
        opacity = torch.where(a < 1.5 / 255, 0.0, a)
    elif case == "margin4":
        opacity = ((a * 255 - 4) / 247).clamp(0, 1).mul(255).round() / 255
    else:
        raise ValueError(case)
    return torch.cat([decoded[:, :3], opacity], 1)


@torch.no_grad()
def measure(name: str, cases: list[str]) -> None:
    path = folder(name)
    prior = json.loads((path / "metrics.json").read_text())
    source, _ = suite.data()
    recorded = np.load(path / "roundtrips.npy", mmap_mode="r")
    color = np.load(folder("0133") / "roundtrips.npy", mmap_mode="r")
    axis = np.load(suite.AXIS, mmap_mode="r")
    target = torch.load(suite.FEATURES, map_location="cpu", weights_only=True)
    assert target["sha256"] == suite.DIGEST == prior["settings"]["transparent"]
    assert color.shape == recorded.shape == source.shape
    out = OUT / (name + ".json")
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(settings=prior["settings"], conditions={})
    if out.exists():
        report = json.loads(out.read_text())
        assert prior["settings"] == report["settings"]
    net = suite.network("cuda")
    for mode in dict.fromkeys(["recorded", *cases]):
        if mode in report["conditions"]:
            print(name, mode, "cached", flush=True)
            continue
        started = time.monotonic()
        features = []
        errors = []
        for start in range(0, suite.COUNT * 2, suite.BATCH):
            ids = np.arange(start, start + suite.BATCH)
            original = suite.to_device(source[ids])
            reconstructed = suite.to_device(recorded[ids])
            output = altered(
                mode,
                original,
                reconstructed,
                suite.to_device(color[ids]) if mode == "ar09_color" else reconstructed,
            )
            backgrounds = suite.background(ids, axis)
            images = suite.blend(output, backgrounds)
            targets = suite.blend(original, backgrounds)
            features.append(suite.inception(net, images).cpu())
            scores = suite.alpha_metrics(original, output)
            values = (images - targets).square().mean((2, 3, 4)).clamp_min(1e-12)
            errors.append(
                torch.stack(
                    [scores["alpha_mae"], scores["edge_mae"], -10 * values.log10().mean(1)], dim=1
                )
            )
        matrix = torch.cat(features)
        alpha, edge, psnr = torch.cat(errors).double().view(-1, 2, 3).nanmean(1).nanmean(0).tolist()
        fid = suite.fid(target["features"], matrix)
        if mode == "recorded":
            expected = prior["rgba"]["metrics"]["native"]
            np.testing.assert_array_equal(
                matrix.numpy(), np.load(path / "render_features.npy", mmap_mode="r")
            )
            np.testing.assert_allclose(
                [fid, alpha, edge, psnr],
                [
                    expected[k]
                    for k in ("composite_patch_fid", "alpha_mae", "edge_mae", "composite_psnr")
                ],
                atol=2e-5,
                rtol=0,
            )
        record = dict(
            fid=fid, alpha_mae=alpha, edge_mae=edge, psnr=psnr, seconds=time.monotonic() - started
        )
        report["conditions"][mode] = record
        print(name, mode, *[round(x, 6) for x in record.values()], flush=True)
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    for name in args.names:
        measure(name, args.cases)


if __name__ == "__main__":
    main()
