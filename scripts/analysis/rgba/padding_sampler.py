"""Intervene on known opaque inputs to a saved RGB DiT without training a new generator."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.paths import BENCHMARK_DATA_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "alpha"))
from flow import pack
from padding_study import (
    BASE,
    OUT,
    REF,
    STEPS,
    UPDATES,
    PaddedRGB,
    decode,
    dit,
    evaluate_photos,
    generate,
    model_for,
    write_json,
)
from probe import identity, vae_for

DATA = BENCHMARK_DATA_DIRECTORY / "ar09_imagenette_128"
RESULTS = OUT / "padding_sampler"
PLOTS = DEV_DIRECTORY / "ar10_rgba" / "images" / "padding_sampler"
CASES = (
    "default",
    "analytic",
    "clamped",
    "quarter",
    "half",
    "three_quarters",
    "early",
    "middle",
    "late",
    "first_half",
    "second_half",
    "zero",
)
RANGES = {
    "early": (2 / 3, 1.0),
    "middle": (1 / 3, 2 / 3),
    "late": (0, 1 / 3),
    "first_half": (0.5, 1.0),
    "second_half": (0, 0.5),
}
CONSTANTS = {
    "analytic": 1.0,
    "clamped": 0.0,
    "quarter": 0.25,
    "half": 0.5,
    "three_quarters": 0.75,
    "zero": 0.0,
}


class KnownSide(nn.Module):
    """Replace the side state supplied to the model while following an exact auxiliary noise trajectory."""

    def __init__(self, model: nn.Module, case: str, template: torch.Tensor) -> None:
        """Receive a frozen predictor and the known standardized [1,64,D−128] opaque template."""
        super().__init__()
        self.model = model
        self.case = case
        self.template = template

    @property
    def patch(self) -> nn.Module:
        return self.model.patch

    def forward(
        self, state: torch.Tensor, sigma: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Noisy [B,64,D], positive time [B], classes [B] to velocity [B,64,D]."""
        t = sigma[:, None, None]
        if self.case in RANGES:
            lo, hi = RANGES[self.case]
            intensity = 1.0 - ((t > lo) & (t <= hi)).float()
        else:
            intensity = CONSTANTS[self.case]
        updated = state.clone()
        noise = state[:, :, BASE:]
        updated[:, :, BASE:] = intensity * noise
        if self.case != "zero":
            updated[:, :, BASE:] += (1 - t) * self.template
        result = self.model(updated, sigma, labels)
        result[:, :, BASE:] = noise / t
        return result


@torch.inference_mode()
def known(owner: str, center: torch.Tensor, scale: torch.Tensor, settings: dict) -> torch.Tensor:
    """Create one [1,64,4*K] fixed standardized opacity template from [1,32+K,1,1] statistics."""
    count = center.size(1) - 32
    if not owner.isdigit():
        if owner == "full":
            assert settings["data"]["constant"] == list(range(32, 48))
        return center.new_zeros((1, 64, 4 * count))
    model, digest = vae_for(owner)
    assert model.separate and digest == settings["weights"]
    x = torch.ones((64, 4, 128, 128), device="cuda")
    x[1:, :3].uniform_()
    raw = model.encode(x)[:, 32:, 0].float()
    assert raw.shape == (64, count, 16, 16)
    assert torch.equal(raw, raw[:1].expand_as(raw))
    value = pack((raw[:1] - center[:, 32:]) / scale[:, 32:]).bfloat16().float()
    return value


def origin(
    owner: str, width: int, seed: int, steps: int, extended: bool
) -> tuple[Path, dict, dict, dict]:
    if extended:
        assert owner in ("rgb", "full")
        folder = OUT / "dit_padding" / str(seed) / f"w{width}-{owner}-1-2-4"
    elif owner == "full":
        folder = OUT / "padded_training" / str(seed) / "padded16-diffuse"
    else:
        folder = REF / str(seed) / ("full" if owner == "rgb" else owner)
    record = json.loads((folder / "metrics.json").read_text())
    key = str(steps) if extended else "matched"
    point = record["training"]["points"][key]
    assert point["steps"] == steps
    reference = record["results"][key]
    if extended:
        reference = reference["default"]
    return folder / point["ema_file"], record, point, reference


@torch.inference_mode()
def run(
    owner: str, seed: int, width: int, multiple: int, extended: bool, draw: int, cases: list[str]
) -> None:
    dit.WIDTH = width
    dit.HEADS = width // 64
    steps = multiple * UPDATES
    path, record, point, original = origin(owner, width, seed, steps, extended)
    assert (
        original["samples"] == 3925
        and original["sampling_seed"] == 810
        and original["steps"] == STEPS
    )
    metadata = record["data"]
    assert identity(DATA / "manifest.json") == metadata["test_sha256"]
    assert 32 <= metadata["channels"] <= 64
    output = f"w{width}-{steps}" if extended else "short"
    if owner != "full":
        output += "-" + owner
    if draw != 810:
        output += "-draw" + str(draw)
    root = RESULTS / str(seed) / output
    plots = PLOTS / str(seed) / output
    for folder in (root, plots):
        folder.mkdir(parents=True, exist_ok=True)
    stats = dict(
        steps=steps,
        draw=point["draw"],
        weights=identity(path),
        owner=owner,
        seed=seed,
        extended=extended,
        width=width,
        sampling_seed=draw,
        hff=None,
        vae="0133",
    )
    channels = 32 if owner == "rgb" else metadata["channels"]
    labels = torch.from_numpy(np.load(DATA / "labels.npy")).long()
    permutation = torch.randperm(len(labels), generator=torch.Generator().manual_seed(710))
    labels = labels[permutation].cuda()
    center = torch.tensor(metadata["center"], device="cuda")[None, :channels, None, None]
    scale = torch.tensor(metadata["scale"], device="cuda")[None, :channels, None, None]
    template = known(owner, center, scale, record)
    stats["side_rms"] = float(template.square().mean().sqrt()) if channels > 32 else 0.0
    model = model_for(4 * channels, seed).cuda().eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    vae = PaddedRGB(max(1, channels - 32)).eval().requires_grad_(False)
    for case in cases:
        result = root / (case + ".json")
        if result.exists():
            previous = json.loads(result.read_text())
            assert all(previous[k] == v for k, v in stats.items())
            continue
        assert case == "default" or channels > 32
        predictor = model if case == "default" else KnownSide(model, case, template)
        latent = generate(predictor, labels, seed=draw)
        if case != "default":
            assert float(latent[:, 32:].abs().max()) < 1e-5
        raw = latent[:, :32] * scale[:, :32] + center[:, :32]
        images = decode(vae, raw, None)
        measured = evaluate_photos(
            images,
            labels,
            root / (case + "_features.pt"),
            plots / (case + ".png"),
            f"{output} {case}",
        )
        measured.update(
            steps=STEPS,
            sampling_seed=draw,
            standardized_rms=float(latent[:, :32].square().mean().sqrt()),
        )
        if case == "default" and draw == 810:
            assert abs(measured["fid"] - original["fid"]) < 1e-4, (measured["fid"], original["fid"])
        write_json(result, dict(**stats, case=case, result=measured))
        print(
            owner,
            width,
            seed,
            steps,
            draw,
            case,
            *(
                round(measured[k], 6)
                for k in ("fid", "kid", "class_accuracy", "nearest_cosine", "standardized_rms")
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--multiples", type=int, nargs="+", default=[1])
    parser.add_argument("--draw", type=int, default=810)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    assert re.fullmatch("rgb|full|[0-9]{4}", args.owner)
    assert args.extended or (args.width == 384 and args.multiples == [1])
    for multiple in args.multiples:
        run(args.owner, args.seed, args.width, multiple, args.extended, args.draw, args.cases)


if __name__ == "__main__":
    main()
