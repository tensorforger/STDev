"""Estimate how much of the local 0133 decoder each student preserves in its hidden states."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.paths import TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, DIT, EXPERIMENT, ROOT, TEMP, verify
from noise import model_for
from response_controls import digest, read, write_json
from steppe_codes import codes

TRAIN = TRAINING_DATA_DIRECTORY / "ar09_distill_0133"
STORE = TEMP / "feature_probe_stratified.pt"
SCORES = ROOT / "probe"
MODES = ("fit", "photo", "steppe", "photo128", "steppe128", "validation", "dit")
BATCH = 4
TAPS = (3, 2, 1)
RIDGE = 0.005
SEED = 38401


def examples(small: bool) -> dict[str, torch.Tensor]:
    """Get FP32 raw [N,32,h,w] crops for calibration and independent evaluation."""
    stream = np.random.default_rng(SEED)
    count = 4 if small else 64
    size = 32
    settings = read(TRAIN / "manifest.json")["source"]
    assert settings["rows"] == 2048 and settings["shard"] == 32
    indices = stream.choice(settings["rows"], count, replace=False)
    positions = 8 * stream.integers(13, size=(count, 2))
    fit = []
    for index, (y, x) in zip(indices, positions, strict=True):
        shard, row = divmod(index, 32)
        for key in ("real", "generated"):
            z = np.load(TRAIN / f"{shard:03d}" / f"{key}_codes.npy", mmap_mode="c")
            fit.append(
                torch.from_numpy(z[row, y : y + size, x : x + size]).permute(2, 0, 1).float()
            )
    high = torch.from_numpy(EXPERIMENT.maps(True)[0])
    generation = codes(EXPERIMENT)
    heldout = stream.choice(1000, count, replace=False)
    photo = []
    steppe = []
    for i, (y, x) in zip(heldout, 8 * stream.integers(13, size=(count, 2)), strict=True):
        photo.append(high[i, :, y : y + size, x : x + size])
        steppe.append(generation[i, :, y : y + size, x : x + size])
    dit = torch.load(DIT, weights_only=True, map_location="cpu", mmap=True)["codes"]
    from common import cache_file

    validation = torch.load(cache_file(BASE), weights_only=True, map_location="cpu", mmap=True)[
        "validation"
    ].float()
    selected = stream.choice(len(dit), 4 * count, replace=False)
    return dict(
        fit=torch.stack(fit),
        photo=torch.stack(photo),
        steppe=torch.stack(steppe),
        photo128=torch.stack(photo)[:, :, 8:24, 8:24].contiguous(),
        steppe128=torch.stack(steppe)[:, :, 8:24, 8:24].contiguous(),
        validation=validation[selected].contiguous(),
        dit=dit[selected].contiguous(),
    )


def stacked(model: torch.nn.Module, z: torch.Tensor, is_teacher: bool) -> list[torch.Tensor]:
    """Get three [N*256,C] matrices at corresponding locations in [N,32,h,w] raw codes."""
    captured = []
    rng = torch.Generator().manual_seed(SEED + 1)

    def record(layer: torch.nn.Module, args: tuple, states: torch.Tensor) -> None:
        """Draw one spatial position in each of 16×16 strata from [B,C,H,W] activations at each scale."""
        stride = states.shape[-1] // 16
        assert stride >= 1 and states.shape[-2:] == (16 * stride, 16 * stride)
        offsets = torch.randint(stride, (len(states), 16, 16, 2), generator=rng)
        rows = torch.arange(16)[None, :, None] * stride + offsets[..., 0]
        columns = torch.arange(16)[None, None, :] * stride + offsets[..., 1]
        tokens = (
            states.permute(0, 2, 3, 1)[torch.arange(len(states))[:, None, None], rows, columns]
            .flatten(0, 2)
            .contiguous()
        )
        assert tokens.shape[0] == len(states) * 256
        if not is_teacher:
            tokens = functional.layer_norm(tokens, (tokens.shape[-1],))
        captured.append(tokens.clone())

    decoder = model.decoder
    if hasattr(decoder, "up"):
        layers = [decoder.up[i].block[-1] for i in TAPS]
    else:
        layers = [decoder[i] for i in (1, 4, 7)]
    handles = [layer.register_forward_hook(record) for layer in layers]
    try:
        for batch in z.split(BATCH):
            model.reconstruct(batch.contiguous(memory_format=torch.channels_last))
    finally:
        for handle in handles:
            handle.remove()
    assert len(captured) == 3 * len(z) // BATCH
    return [torch.cat(captured[i::3]) for i in range(3)]


@torch.no_grad()
def prepare(smoke: bool) -> None:
    """Extract unclipped standardized scores in the original PCA basis, independently on CPU."""
    start = time.monotonic()
    rgb = model_for(BASE, "cpu").eval().requires_grad_(False)
    inputs = examples(smoke)
    projection = torch.load(TRAIN / "projection.pt", weights_only=True, map_location="cpu")[
        "projection"
    ]
    targets = {}
    for mode, codes_in in inputs.items():
        hidden = stacked(rgb, codes_in, True)
        values = [x @ p["weight"] + p["bias"] for x, p in zip(hidden, projection, strict=True)]
        assert all(torch.isfinite(y).all() for y in values)
        targets[mode] = values
        print(
            mode,
            len(codes_in),
            [round(float(x.std()), 4) for x in values],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    STORE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            source=verify(BASE),
            seed=SEED,
            inputs=inputs,
            projection=digest(TRAIN / "projection.pt"),
            targets=targets,
            smoke=smoke,
        ),
        STORE.with_suffix(".tmp"),
    )
    STORE.with_suffix(".tmp").replace(STORE)


def estimate(inputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> dict:
    """Fit one affine ridge map on [N,C] student features and test on aligned [N,D] targets."""
    x = inputs["fit"].double()
    y = targets["fit"].double()
    scale = x.std(0).clamp_min(1e-6)
    offset = x.mean(0)
    center = y.mean(0)
    x = (x - offset) / scale
    d = x.shape[1]
    normal = x.T @ x + RIDGE * len(x) * torch.eye(d, dtype=torch.float64)
    weights = torch.linalg.solve(normal, x.T @ (y - center))
    output = {}
    for mode, values in inputs.items():
        expected = targets[mode].double()
        estimate = (values.double() - offset) / scale @ weights + center
        errors = (estimate - expected).square().view(-1, 256, expected.shape[-1]).mean((1, 2))
        reference = (expected - center).square().view(-1, 256, expected.shape[-1]).mean((1, 2))
        output[mode] = dict(
            r2=float(1 - errors.sum() / reference.sum()),
            error=errors.tolist(),
            variance=reference.tolist(),
        )
    return output


@torch.no_grad()
def probe(name: str, smoke: bool) -> None:
    start = time.monotonic()
    model = model_for(name, "cpu").eval().requires_grad_(False)
    data = torch.load(STORE, weights_only=True, map_location="cpu", mmap=True)
    assert data["source"] == verify(BASE) and data["seed"] == SEED and data["smoke"] == smoke
    features = {key: stacked(model, images, False) for key, images in data["inputs"].items()}
    targets = data["targets"]
    scores = []
    for layer in range(3):
        scores.append(
            estimate(
                {k: v[layer] for k, v in features.items()},
                {k: v[layer] for k, v in targets.items()},
            )
        )
    summary = {k: [round(s[k]["r2"], 4) for s in scores] for k in MODES}
    print(name, summary, round(time.monotonic() - start, 2), flush=True)
    if not smoke:
        write_json(
            SCORES / f"{name}.json",
            dict(
                verified=verify(name),
                source=data["source"],
                seed=SEED,
                projection=data["projection"],
                ridge=RIDGE,
                summary=summary,
                raw=scores,
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.smoke)
    for name in args.models:
        probe(name, args.smoke)


if __name__ == "__main__":
    main()
