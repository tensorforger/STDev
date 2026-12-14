"""Measure how much of a generation change comes from predicting additional coordinates."""

import argparse
import hashlib
import json
import sys

import torch
from torch import nn

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(PHASE / "learnability"))
from probe import (
    DATASET,
    SECONDS,
    UPDATES,
    Probe,
    decode,
    evaluate,
    evaluate_layers,
    evaluation_reference,
    extract,
    network,
    prepare,
    source,
    vae_for,
    write_json,
)

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "width_probe"
IMAGES = DEV_DIRECTORY / "ar10_rgba" / "images" / "width_probe"


class Embedding(nn.Module):
    """Use a fixed 64-channel container with choices for how it carries the original means."""

    latent_channels = 64
    separate = True

    def __init__(self, parent: nn.Module, mode: str) -> None:
        super().__init__()
        self.parent = parent
        self.mode = mode
        self.width = parent.latent_channels - 32
        assert parent.separate and 0 < self.width <= 32
        if mode == "repeat":
            assert 32 % self.width == 0 and self.width < 32
        if mode == "pca":
            assert self.width == 32
            record = torch.load(
                TRAINING_DATA_DIRECTORY / "ar10_gray_0133" / "basis.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.register_buffer("rotation", record["centered"]["basis"].cuda())
            self.register_buffer("inverse", torch.linalg.inv(self.rotation.double()))
        if mode == "solid":
            assert self.width == 32
            code = parent.encode(torch.ones((1, 4, 128, 128), device="cuda"))
            self.register_buffer("solid", code[:, 32:].contiguous())
            self.constants = {}

    @torch.no_grad()
    def opaque(self, count: int) -> torch.Tensor:
        """Opaque [N,32,1,16,16] raw bf16-derived means computed at the requested batch shape."""
        if count not in self.constants:
            pixels = torch.ones((count, 4, 128, 128), device=self.solid.device)
            values = self.parent.encode(pixels)[:, 32:].contiguous()
            assert torch.equal(values, values[:1].expand_as(values))
            self.constants[count] = values[:1].clone()
        return self.constants[count].expand(count, -1, -1, -1, -1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Straight RGBA [N,4,128,128] in [0,1] to raw FP32 codes [N,64,1,16,16]."""
        codes = self.parent.encode(x)
        side = codes[:, 32:]
        if self.mode == "pad":
            side = torch.cat(
                (side, side.new_zeros((len(side), 32 - self.width, *side.shape[2:]))), dim=1
            )
        elif self.mode == "repeat":
            side = side.repeat(1, 32 // self.width, 1, 1, 1)
        elif self.mode == "pca":
            side = torch.einsum("oc,bctij->botij", self.rotation.double(), side.double()).float()
        elif self.mode == "solid":
            side = torch.zeros_like(side)
        else:
            raise ValueError(self.mode)
        return torch.cat((codes[:, :32], side), 1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw [N,64,1,16,16] samples to straight RGBA [N,4,128,128] in the original decoder scale."""
        side = codes[:, 32:]
        if self.mode == "pad":
            side = side[:, : self.width]
        elif self.mode == "repeat":
            side = side.reshape(len(side), 32 // self.width, self.width, 1, 16, 16).mean(1)
        elif self.mode == "pca":
            side = torch.einsum("co,botij->bctij", self.inverse, side.double()).float()
        elif self.mode == "solid":
            side = self.opaque(len(side))
        return self.parent.decode(torch.cat((codes[:, :32], side), 1))


@torch.no_grad()
def verify(model: Embedding, task: str) -> dict:
    """Test roundtrip identity on every held-out image, including measured PCA rounding differences."""
    folder = DATASET if task == "layers" else "ar09_imagenette_128"
    data, _ = source(BENCHMARK_DATA_DIRECTORY / folder, False)
    differences = []
    solid_difference = 0.0
    changed = 0
    total = 0
    for start in range(0, len(data), 64):
        pixels = torch.from_numpy(data[start : start + 64]).cuda().permute(0, 3, 1, 2).float() / 255
        if task == "photo":
            pixels = torch.cat((pixels, torch.ones_like(pixels[:, :1])), 1)
        z = model.parent.encode(pixels)
        wide = model.encode(pixels)
        assert torch.equal(z[:, :32], wide[:, :32])
        if model.mode == "solid":
            solid_difference = max(solid_difference, float((z[:, 32:] - model.solid).abs().max()))
            assert torch.equal(z[:, 32:], model.opaque(len(z)))
        expected = model.parent.decode(z).clamp(0, 1).mul(255).round()
        actual = model.decode(wide).clamp(0, 1).mul(255).round()
        assert torch.equal(actual[:, :3], expected[:, :3])
        changed += int((actual[:, 3] != expected[:, 3]).sum())
        total += expected[:, 3].numel()
        differences.append((actual - expected).abs().flatten(1).amax(1))
    v = torch.cat(differences)
    if model.mode == "pca":
        assert v.max() <= 1 and changed / total < 1e-4, (v.max(), changed, total)
    else:
        assert v.max() == 0, (v.max(), changed, total)
    return dict(
        single_example_max_abs=solid_difference,
        maximum_byte_difference=float(v.max()),
        tested=len(v),
        changed=changed,
        opacity_pixels=total,
    )


def run(name: str, task: str, mode: str, seed: int, smoke: bool) -> None:
    assert mode != "solid" or task == "photo"
    assert mode not in ("pca", "solid") or name == "0028"
    parent, weights = vae_for(name)
    parent.requires_grad_(False).eval()
    model = Embedding(parent, mode).eval()
    experiment = name + "-" + mode
    output = (
        (DEV_DIRECTORY / "ar10_rgba" / "smoke_width" if smoke else OUT)
        / task
        / str(seed)
        / experiment
    )
    output.mkdir(exist_ok=True, parents=True)
    file = output / "metrics.json"
    settings = dict(
        name=name,
        weights=weights,
        task=task,
        mode=mode,
        seed=seed,
        smoke=smoke,
        posterior="mean",
        hff=None,
        dtype="bf16",
    )
    if mode == "pca":
        settings["basis"] = hashlib.sha256(model.rotation.cpu().numpy().tobytes()).hexdigest()
    if file.exists() and not smoke:
        assert json.loads(file.read_text())["settings"] == settings
        return
    record = dict(settings=settings, identity=verify(model, task))
    training, meta = prepare(model, task, smoke, False)
    record["data"] = meta
    real = (
        evaluation_reference(BENCHMARK_DATA_DIRECTORY / DATASET)
        if task == "layers" and not smoke
        else None
    )
    raw = training.pop("raw_validation")
    if task == "layers" and not smoke:
        values = decode(model, raw, None)
        record["reconstruction"] = evaluate_layers(
            real, extract(values, training["classes"], network("cuda"))
        )
        del values
    del raw
    torch.cuda.empty_cache()
    learner = Probe(training.pop("training"), training.pop("labels"), seed)
    record["training"] = learner.run(output, smoke, UPDATES, SECONDS)
    del learner
    torch.cuda.empty_cache()
    plots = output / "plots" if smoke else IMAGES / task / str(seed)
    plots.mkdir(exist_ok=True, parents=True)
    record["results"] = {}
    processed = {}
    for key in ("matched", "timed"):
        path = output / record["training"]["points"][key]["ema_file"]
        if path not in processed:
            processed[path] = evaluate(
                training, meta, model, task, output, plots, experiment, key, path, seed, smoke, real
            )
        record["results"][key] = processed[path]
    write_json(file, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("task", choices=["photo", "layers"])
    parser.add_argument("mode", choices=["pad", "repeat", "solid", "pca"])
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.name, args.task, args.mode, args.seed, args.smoke)


if __name__ == "__main__":
    main()
