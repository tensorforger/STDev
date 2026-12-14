"""Trace the magnitude and content of one-way contributions on the fixed robustness slice."""

import argparse
import hashlib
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
sys.path.insert(0, str(PHASE / "learnability"))
sys.path.insert(0, str(PHASE))
from grayscale import describe
from robustness import corpus, pixels

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "read_rms"


class Record:
    """Collect per-view RMS of inputs and the added signal, separating the spatial variation."""

    def __init__(self) -> None:
        self.samples: list[torch.Tensor] = []

    def __call__(
        self, module: nn.Module, inputs: tuple[torch.Tensor, torch.Tensor], output: torch.Tensor
    ) -> None:
        """Trace signed [N,A,H,W] features updated by a read from [N,C,H,W]."""
        side, color = inputs
        change = output.float() - side.float()
        means = change.mean((2, 3))
        self.samples.append(
            torch.stack(
                (
                    color.float().square().mean((1, 2, 3)),
                    side.float().square().mean((1, 2, 3)),
                    change.square().mean((1, 2, 3)),
                    means.square().mean(1),
                ),
                dim=-1,
            )
        )

    def summary(self, indices: np.ndarray) -> dict[str, float]:
        """Aggregate over the same subset of views for every layer."""
        x = torch.cat(self.samples)[indices].cpu().double()
        color, side, change, average = x.mean(0).numpy()
        assert np.isfinite(x.numpy()).all()
        return dict(
            color=float(np.sqrt(color)),
            side=float(np.sqrt(side)),
            update=float(np.sqrt(change)),
            relative=float(np.sqrt(change / (side + 1e-12))),
            spatial=float(np.sqrt(max(0, change - average))),
            spatial_fraction=float(max(0, change - average) / (change + 1e-12)),
        )


@torch.inference_mode()
def measure(name: str, step: str, device: str, batch_size: int) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    checkpoint = experiment.directory() / "checkpoints" / (step + ".pt")
    model = experiment.build().eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True))
    config = sys.modules[type(model).__module__]
    assert config.FROZEN and config.PREVIOUS == "0133" and model.separate
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
    _, held, labels = corpus(False)
    rgba = pixels(held, device)
    result = dict(weights=digest, step=step, device=device, precision=str(dtype), measurements={})
    records = {}
    handles = []
    for phase, links in [
        ("encoder", model.alpha.encode_links),
        ("decoder", model.alpha.decode_links),
    ]:
        for index, block in enumerate(links):
            if getattr(block, "projection", None) is None:
                continue
            key = f"{phase}_{index:02}"
            records[key] = Record()
            handles.append(block.register_forward_hook(records[key]))
    outputs = []
    for image in rgba.split(batch_size):
        if config.ENCODER_FLOW == config.DECODER_FLOW == "none":
            side = model.alpha.encode((2 * image[:, 3:] - 1).to(dtype))[0]
            pred = (1 + model.alpha.decode(side.to(dtype))) / 2
        else:
            codes = model.encode(image)
            pred = model.decode(codes)[:, 3:].contiguous()
        outputs.append(pred)
    for handle in handles:
        handle.remove()
    guesses = torch.cat(outputs)
    result["matte"] = describe(rgba[:, 3:], guesses, labels)
    print(name, step, json.dumps(result["matte"]), flush=True)
    for label, mask in [
        ("native", np.isin(labels, ("text", "art", "cutout", "soft"))),
        ("photo", labels == "photo"),
        ("external", np.isin(labels, ("fur", "aim_transparent"))),
    ]:
        result["measurements"][label] = {k: v.summary(mask) for k, v in records.items()}
    for phase in ("encoder", "decoder"):
        subset = {k: v for k, v in result["measurements"]["native"].items() if k.startswith(phase)}
        if not subset:
            continue
        top = sorted(subset, key=lambda key: subset[key]["spatial"], reverse=True)
        print(
            name,
            phase,
            "largest spatial RMS",
            [(k, round(subset[k]["spatial"], 5), round(subset[k]["relative"], 5)) for k in top[:5]],
            flush=True,
        )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{name}_{step}_{device}.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--step", choices=("matched", "model"), default="matched")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    for name in args.models:
        measure(name, args.step, args.device, args.batch)


if __name__ == "__main__":
    main()
