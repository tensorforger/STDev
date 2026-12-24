"""Fit a shared velocity head after block removal and measure the change on separate crops."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import MODELS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.depth import sample, select_blocks
from stdev.pipelines.taiga.gains import apply_gains
from stdev.pipelines.taiga.trajectory import refine, trajectory

sys.path.insert(0, str(Path(__file__).parent))
from fit_gains import OUTPUT, load, pairs, stats


@torch.no_grad()
def run(number: int, iterations: int) -> None:
    cache = json.loads((OUTPUT / f"gains_{number:04d}_48.json").read_bytes())
    spec = cache["settings"]
    torch.set_num_threads(spec["threads"])
    path = RESEARCH_OUTPUTS_DIRECTORY / f"ar12_taiga/run_{number:04d}/checkpoints/model.safetensors"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    weights = load_file(path)
    model = load(number, "model")
    train_count = spec["fit"]
    truth, _, frames, _ = pairs(
        model.source, spec["start"], train_count + spec["check"], torch.device("cpu")
    )
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    metric = _LPIPS(net="vgg").eval().requires_grad_(False)
    random = torch.Generator().manual_seed(spec["seed"])
    training, tests = [
        [sample(model, x, spec["size"], random) for x in group.split(spec["batch"])]
        for group in (frames[:train_count], frames[train_count:])
    ]
    results = []
    for item in cache["rows"]:
        if item["mode"] != "adjusted":
            continue
        depth = item["depth"]
        reduced = load(number, "model")
        reduced.predictor.blocks = reduced.predictor.blocks[:depth]
        state = apply_gains(select_blocks(weights, item["indices"]), item["gains"])
        reduced.load_state_dict(state)
        updated, losses = refine(reduced, training, iterations)
        reduced.load_state_dict(state | updated)
        values = stats(reduced, tests, truth[train_count:], metric)
        name = f"velocity_{number:04d}_{depth}_{iterations}"
        report = dict(
            depth=depth,
            indices=item["indices"],
            gains=item["gains"],
            parent_sha256=digest,
            losses=losses,
            **values,
        )
        print(name, losses, "held", item["rms"], "to", values["rms"], flush=True)
        metadata = {k: json.dumps(report[k]) for k in ("indices", "gains")}
        save_file(
            updated, OUTPUT / (name + ".safetensors"), metadata=metadata | {"parent_sha256": digest}
        )
        results.append(report)
    original = load(number, "model")
    original.predictor.blocks = original.predictor.blocks[:2]
    original.float()
    x = training[0]
    x = type(x)(x.base.float(), x.shared.float(), x.noise, x.target)
    for count, shift in ((1, 1.0), (2, 2 / 3), (3, 5 / 6), (4, 1.25)):
        original.calls, original.shift = count, shift
        design, _, prediction = trajectory(original, x)
        projection = original.predictor.output
        expected = design @ torch.cat([projection.weight, projection.bias[:, None]], 1).T
        torch.testing.assert_close(expected, prediction, atol=4e-5, rtol=4e-5)
    data = dict(settings=spec, iterations=iterations, rows=results)
    (OUTPUT / f"velocity_{number:04d}_{iterations}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("--iterations", type=int, default=4)
    args = parser.parse_args()
    run(args.number, args.iterations)
