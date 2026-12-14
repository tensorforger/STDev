"""Replay the frozen native composite FID on a matched-update checkpoint without redoing Axis."""

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "at_updates"
sys.path.insert(0, str(PHASE))
import transparent


@torch.no_grad()
def replay(name: str, verify: bool) -> None:
    begin = time.monotonic()
    task = load_run(PHASE / "runs" / f"run_{name}.py")
    directory = task.directory()
    record = json.loads((directory / "train.json").read_text())
    snapshot = record["snapshots"][0] if record["snapshots"] else None
    if not verify and snapshot is None:
        print(name, "no matched snapshot at this budget", flush=True)
        return
    checkpoint = "model.pt" if verify else "matched.pt"
    with (directory / "checkpoints" / checkpoint).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metrics = directory / ("benchmark" if verify else "benchmark_matched/paired") / "metrics.json"
    benchmark = json.loads(metrics.read_text())
    assert benchmark["settings"]["weights"] == digest
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / (name + ("-replay" if verify else "") + ".json")
    if file.exists() and json.loads(file.read_text())["weights"] == digest:
        print(name, "already measured", flush=True)
        return
    model = task.load(checkpoint=checkpoint)
    source, _ = transparent.data()
    axis = np.load(transparent.AXIS, mmap_mode="r")
    net = transparent.network("cuda")
    parts = []
    alpha = []
    for start in range(0, 2 * transparent.COUNT, transparent.BATCH):
        indices = np.arange(start, start + transparent.BATCH)
        image = transparent.to_device(source[indices])
        output = model.decode(model.encode(image)).float()
        assert output.shape == image.shape and output.isfinite().all()
        output = output.clamp(0, 1).mul(255).round().div(255)
        alpha.append((image[:, 3:] - output[:, 3:]).abs().mean((1, 2, 3)))
        samples = transparent.blend(output, transparent.background(indices, axis))
        parts.append(transparent.inception(net, samples).cpu())
    predicted = torch.cat(parts)
    opacity = float(torch.cat(alpha).double().mean())
    target = torch.load(transparent.FEATURES, map_location="cpu", weights_only=True)
    assert target["sha256"] == transparent.DIGEST
    score = transparent.fid(target["features"], predicted)
    if verify:
        reference = benchmark["rgba"]["metrics"]["native"]
        assert abs(score - reference["composite_patch_fid"]) < 1e-5
        assert abs(opacity - reference["alpha_mae"]) < 1e-7
        np.testing.assert_array_equal(
            predicted.numpy(),
            np.load(directory / "benchmark" / "render_features.npy", mmap_mode="r"),
        )
    result = dict(
        name=name,
        weights=digest,
        checkpoint=checkpoint,
        training=record["steps"] if verify else snapshot["steps"],
        batch=record["initial"]["batch"] if verify else snapshot["batch"],
        reference=transparent.DIGEST,
        samples=int(predicted.size(0) * predicted.size(1)),
        fid=score,
        alpha_mae=opacity,
        seconds=time.monotonic() - begin,
    )
    file.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        name,
        checkpoint,
        result["training"],
        score,
        opacity,
        round(result["seconds"], 2),
        "s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        replay(name, args.verify)


if __name__ == "__main__":
    main()
