"""Replay intermediate side checkpoints with the original frozen RGB byte reconstructions."""

import argparse
import hashlib
import json
import re
import sys
import time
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

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "width"


def digest(file: Path) -> str:
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def predict(model: nn.Module, source: torch.Tensor) -> torch.Tensor:
    """From straight unit [B,4,H,W] decode just the opacity to byte-aligned [B,1,H,W] in [0,1]."""
    image = source.mul(2).sub(1).bfloat16()
    extra = model.alpha.encode(image[:, 3:])[0]
    blank = extra.new_zeros((len(extra), 32, *extra.shape[-2:])).contiguous(
        memory_format=torch.channels_last
    )
    z = torch.cat((blank, extra), 1).bfloat16()
    output = model.alpha.decode(z[:, 32:]).float().add(1).mul(0.5)
    assert torch.isfinite(output).all()
    return output.clamp(0, 1).mul(255).round().div(255)


@torch.no_grad()
def measure(name: str, smoke: bool) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    assert config.FROZEN and config.PREVIOUS == "0133" and config.SPLIT
    assert config.ENCODER_FLOW == config.DECODER_FLOW == "none"
    model = experiment.load()
    directory = folder(name)
    weights = directory.parent / "checkpoints"
    setup = json.loads((directory / "metrics.json").read_text())
    train = json.loads((directory.parent / "train.json").read_text())
    assert setup["settings"]["weights"] == digest(weights / "model.pt")
    source, rows = suite.data()
    labels = np.array([row["kind"] for row in rows])
    groups = {key: np.flatnonzero(labels == key) for key in sorted(set(labels))}
    groups["native"] = np.arange(suite.COUNT)
    recorded = np.load(directory / "roundtrips.npy", mmap_mode="r")
    original = np.load(folder("0133") / "roundtrips.npy", mmap_mode="r")
    assert original.shape == source.shape == recorded.shape
    axis = np.load(suite.AXIS, mmap_mode="r")
    reference = torch.load(suite.FEATURES, map_location="cpu", weights_only=True)
    assert reference["sha256"] == suite.DIGEST == setup["settings"]["transparent"]
    report = dict(name=name, settings=setup["settings"], channels=model.latent_channels, points={})
    net = suite.network("cuda")
    for step in [weights / "model.pt", *sorted(weights.glob("side_*.pt"))]:
        start = time.monotonic()
        final = step.name == "model.pt"
        if final:
            info = dict(steps=train["steps"], seconds=train["seconds"])
        else:
            snapshot = torch.load(step, map_location="cpu", weights_only=True)
            model.alpha.load_state_dict(snapshot.pop("alpha"), strict=True)
            info = snapshot
            assert step.stem == "side_" + str(info["steps"])
        alpha = []
        generated = []
        end = suite.BATCH if smoke else len(source)
        for i in range(0, end, suite.BATCH):
            idx = np.arange(i, min(i + suite.BATCH, end))
            image = suite.to_device(source[idx])
            result = suite.to_device(recorded[idx])
            mask = predict(model, image)
            if final:
                np.testing.assert_array_equal(original[idx, :, :, :3], recorded[idx, :, :, :3])
                torch.testing.assert_close(result[:, 3:], mask, rtol=0, atol=0)
            result[:, 3:] = mask
            alpha.append(suite.alpha_metrics(image, result))
            if idx[0] < suite.COUNT * 2:
                render = suite.blend(result, suite.background(idx, axis))
                generated.append(suite.inception(net, render).cpu())
        features = torch.cat(generated)
        if final:
            cached = np.load(directory / "render_features.npy", mmap_mode="r")
            np.testing.assert_array_equal(features.numpy(), cached[: len(features)])
        if smoke:
            print(name, step.name, "side forward succeeded", flush=True)
            continue
        scalars = {k: torch.cat([part[k] for part in alpha]).cpu() for k in alpha[0]}
        scores = {key: suite.reduce_metrics(scalars, ids) for key, ids in groups.items()}
        fid = suite.fid(reference["features"], features)
        if final:
            for k, v in scores["native"].items():
                assert abs(v - setup["rgba"]["metrics"]["native"][k]) < 1e-6
            assert abs(fid - setup["rgba"]["metrics"]["native"]["composite_patch_fid"]) < 1e-5
        report["points"][str(info["steps"])] = dict(
            **info, metrics=scores, fid=fid, sha256=digest(step), file=step.name
        )
        print(
            name,
            info["steps"],
            round(info["seconds"], 2),
            round(fid, 5),
            round(scores["native"]["alpha_mae"], 6),
            round(scores["native"]["edge_mae"], 6),
            round(scores["aim_transparent"]["alpha_mae"], 6),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    if not smoke:
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / (name + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name in args.models:
        measure(name, args.smoke)


if __name__ == "__main__":
    main()
