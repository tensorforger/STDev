"""Compare post-sampling RGB input fits using the matched calibration rows of the depth search."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import MODELS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.depth import sample, select_blocks
from stdev.pipelines.taiga.gains import apply_gains
from stdev.pipelines.taiga.medium_inputs import concatenate, fit_projection, fold
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).parent))
from fit_gains import OUTPUT, compare, load, pairs


@torch.no_grad()
def run(number: int) -> None:
    cache = json.loads((OUTPUT / f"gains_{number:04d}_48.json").read_bytes())
    settings = cache["settings"]
    torch.set_num_threads(settings["threads"])
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    metric = _LPIPS(net="vgg").eval().requires_grad_(False)
    weights = load_file(
        RESEARCH_OUTPUTS_DIRECTORY / f"ar12_taiga/run_{number:04d}/checkpoints/model.safetensors"
    )
    model = load(number, "model")
    train = settings["fit"]
    truth, local, frames, _ = pairs(
        model.source, settings["start"], train + settings["check"], torch.device("cpu")
    )
    batch = settings["batch"]
    random = torch.Generator().manual_seed(settings["seed"])
    examples = [sample(model, x, settings["size"], random) for x in frames.split(batch)]
    target = torch.cat([item.target for item in examples])
    scale = model.std.float() * model.scale.float()
    rows = []
    for row in cache["rows"]:
        if row["mode"] != "adjusted":
            continue
        depth = row["depth"]
        pruned = load(number, "model")
        pruned.predictor.blocks = pruned.predictor.blocks[:depth]
        state = apply_gains(select_blocks(weights, row["indices"]), row["gains"])
        pruned.load_state_dict(state)
        prediction = torch.cat([pruned.sample(e.base, e.shared, e.noise) for e in examples])
        for method in ("sampled", "combined"):
            use_native = method == "combined"
            inputs = local if use_native else None
            mapping = fit_projection(
                prediction[:train], target[:train], local[:train] if use_native else None
            )
            moved = concatenate(prediction, inputs)
            adjusted = functional.conv2d(moved, mapping[:, :-1, None, None], mapping[:, -1])
            variance = ((adjusted - target) / scale).square().mean((1, 2, 3))
            compact = Transport(
                model.source,
                readout="medium",
                depth=depth,
                calls=model.calls,
                native_skip=use_native,
            )
            compact.load_state_dict(fold(state, mapping))
            x = moved[:1].float()
            for idx in (0, "condition"):
                base = f"rgb.{idx}"
                old = functional.conv2d(
                    adjusted[:1], state[base + ".weight"], state[base + ".bias"]
                )
                layer = compact.rgb[0] if idx == 0 else compact.rgb.condition
                torch.testing.assert_close(layer(x), old, atol=1e-4, rtol=5e-5)
            compact.eval().requires_grad_(False).to(
                dtype=torch.bfloat16, memory_format=torch.channels_last
            )
            pieces = []
            for features, reference in zip(
                moved[train:].split(batch), truth[train:].split(batch), strict=True
            ):
                image = compact.rgb(
                    features.bfloat16().contiguous(memory_format=torch.channels_last)
                )
                pieces.append(compare(image, reference, metric))
            stats = torch.cat(pieces)
            report = dict(
                mode=method,
                depth=depth,
                indices=row["indices"],
                gains=row["gains"],
                rms=variance[train:].mean().sqrt().item(),
                fit=variance[:train].mean().sqrt().item(),
                psnr=stats[:, 0].tolist(),
                lpips=stats[:, 4].tolist(),
                map=mapping.tolist(),
            )
            rows.append(report)
            print(
                number,
                depth,
                method,
                report["rms"],
                stats[:, 0].mean().item(),
                stats[:, 4].mean().item(),
                flush=True,
            )
    out = OUTPUT / f"input_{number:04d}.json"
    out.write_text(json.dumps(dict(settings=settings, rows=rows), allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    run(parser.parse_args().number)
