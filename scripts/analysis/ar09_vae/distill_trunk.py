"""Evaluate how much detail a single token makes linearly available before the first upsample."""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, ROOT, TEMP, verify
from distill_probe import BATCH, RIDGE, SEED, STORE, TRAIN, estimate
from noise import model_for
from response_controls import digest, write_json
from response_swap import lowpass

MODES = ("fit", "photo", "steppe", "dit")
REFERENCE = TEMP / "trunk_tiles.pt"
OUT = ROOT / "trunk"


def gather(
    z: torch.Tensor, rng: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Indices for one token per stratum of a raw [B,32,S,S] latent, S either 16 or 32."""
    n, c, h, w = z.shape
    assert n == BATCH and h == w and h in (16, 32) and c == 32
    stride = h // 16
    draws = torch.randint(stride, (n, 16, 16, 2), generator=rng)
    for k in (2, 4):
        torch.randint(stride * k, (n, 16, 16, 2), generator=rng)
    rows = torch.arange(16)[None, :, None] * stride + draws[..., 0]
    cols = torch.arange(16)[None, None, :] * stride + draws[..., 1]
    return torch.arange(n)[:, None, None], rows, cols


def snapshots(model: torch.nn.Module, z: torch.Tensor, reference: bool) -> dict[str, torch.Tensor]:
    """Raw [N,32,S,S] codes to [N*256,C] maps sampled at matched sites of the base grid."""
    rng = torch.Generator().manual_seed(SEED + 1)
    collected = {}
    decoder = model.decoder
    for part in z.split(BATCH):
        site = gather(part, rng)
        inputs = part.contiguous(memory_format=torch.channels_last)
        fields = {}
        if hasattr(decoder, "up"):
            if reference:
                fields["z"] = inputs
            state = decoder.conv_in(inputs)
            fields["stem"] = state
            state = decoder.mid(state, zq=inputs)
            fields["mid"] = state
            for index, block in enumerate(decoder.up[3].block):
                state = block(state, inputs)
                fields[f"block{index + 1}"] = state
            if reference:
                state = decoder.up[3].upsample(state)
                for level in (2, 1, 0):
                    for block in decoder.up[level].block:
                        state = block(state, inputs)
                    if level:
                        state = decoder.up[level].upsample(state)
                state = decoder.conv_out(decoder.nonlinearity(decoder.norm_out(state, inputs)))
                rgb = (state + 1).mul(127.5).clamp(0, 255)
                fields["pixel"] = functional.pixel_unshuffle(rgb, 8)
                fields["detail"] = functional.pixel_unshuffle(rgb - lowpass(rgb), 8)
                if not collected:
                    actual = (model.reconstruct(inputs) + 1).mul(127.5).clamp(0, 255)
                    torch.testing.assert_close(rgb, actual, atol=1e-4, rtol=1e-5)
        else:
            fields["trunk"] = decoder[1](decoder[0](inputs))
        for key, value in fields.items():
            tokens = value.movedim(1, -1)[site].flatten(0, 2).contiguous()
            assert tokens.isfinite().all() and len(tokens) == len(inputs) * 256
            collected.setdefault(key, []).append(tokens)
    return {key: torch.cat(values) for key, values in collected.items()}


@torch.no_grad()
def probe(name: str, smoke: bool) -> None:
    data = torch.load(STORE, map_location="cpu", weights_only=True, mmap=True)
    identity = dict(
        teacher=verify(BASE),
        seed=SEED,
        projection=digest(TRAIN / "projection.pt"),
        source=digest(STORE),
    )
    assert data["source"] == identity["teacher"] and not data["smoke"] and data["seed"] == SEED
    assert data["projection"] == identity["projection"]
    clock = time.monotonic()
    model = model_for(name, "cpu").eval().requires_grad_(False)
    parts = {}
    truth = {}
    modes = MODES[:1] if smoke else MODES
    for mode in modes:
        z = data["inputs"][mode]
        if smoke:
            z = z[:8]
        parts[mode] = snapshots(model, z, name == BASE)
        truth[mode] = data["targets"][mode][0][: len(z) * 256]
        print(name, mode, len(z), round(time.monotonic() - clock, 2), flush=True)
    if name == BASE:
        base = torch.load(TRAIN / "projection.pt", map_location="cpu", weights_only=True)[
            "projection"
        ][0]
        for mode in modes:
            actual = parts[mode]["block3"] @ base["weight"] + base["bias"]
            torch.testing.assert_close(actual, truth[mode], atol=1e-4, rtol=1e-4)
        targets = {key: {m: parts[m].pop(key) for m in modes} for key in ("pixel", "detail")}
        if not smoke:
            torch.save(dict(identity=identity, targets=targets), REFERENCE.with_suffix(".tmp"))
            REFERENCE.with_suffix(".tmp").replace(REFERENCE)
    else:
        info = torch.load(REFERENCE, map_location="cpu", weights_only=True, mmap=True)
        assert info["identity"] == identity
        targets = info["targets"]
        if smoke:
            targets = {key: {"fit": v["fit"][:2048]} for key, v in targets.items()}
    targets["pca"] = truth
    output = {}
    for key in parts["fit"]:
        values = {m: parts[m][key] for m in modes}
        row = dict(width=values["fit"].shape[-1], rms=values["fit"].square().mean().sqrt().item())
        for measurement, target in targets.items():
            row[measurement] = estimate(values, target)
        output[key] = row
        print(
            name,
            key,
            row["width"],
            round(row["rms"], 4),
            [[round(row[k][m]["r2"], 4) for m in modes] for k in targets],
            flush=True,
        )
    if not smoke:
        write_json(
            OUT / (name + ".json"),
            dict(name=name, identity=identity, weights=verify(name), ridge=RIDGE, results=output),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for entry in args.models:
        probe(entry, args.smoke)
