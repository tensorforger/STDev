"""Audit signed changes for real Steppe edits and matched synthetic noise in 0133 coordinates."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, EXPERIMENT, ROOT, TEMP, verify
from frozen_curve import payload, read
from noise import OUTPUT as NOISE
from noise import decode, encode, load_images, metrics
from protocol import get_vae, write_json
from response_controls import digest
from response_perturb import BATCH, OUTPUT, SEED, errors, summary
from response_swap import lowpass
from seams import gradient_profile, phase_profile, summarize
from steppe_codes import codes

ARCHIVE = TEMP / "targets"
DEST = ROOT / "noise"
MODES = ("clean", "full", "white_full")


@torch.no_grad()
def cache(smoke: bool) -> None:
    """Restore a subset of round 37's reference renders and verify the resulting energy tables."""
    model = get_vae(BASE).eval().requires_grad_(False)
    previous = read(OUTPUT / "data.json")
    rows = previous["rows"]
    high = torch.from_numpy(EXPERIMENT.maps(True)[0][rows])
    generated = codes(EXPERIMENT)[rows]
    assert payload(high) == previous["original"] and payload(generated) == previous["predicted"]
    change = generated - high
    white = torch.randn(change.shape, generator=torch.Generator().manual_seed(SEED + 971))
    white *= (
        change.square().mean((2, 3), keepdim=True).sqrt()
        / white.square().mean((2, 3), keepdim=True).sqrt()
    )
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    records = {}
    for i in range(0, BATCH if smoke else len(rows), BATCH):
        part = slice(i, i + BATCH)
        raw = dict(
            clean=high[part].clone(),
            full=generated[part].clone(),
            white_full=high[part] + white[part],
        )
        images = {k: decode(model, v.cuda()).float().cpu() for k, v in raw.items()}
        assert all(torch.isfinite(y).all() for y in images.values())
        if not smoke:
            path = ARCHIVE / f"{i:03d}.pt"
            torch.save(dict(raw=raw, images=images), path)
            records[path.name] = digest(path)
    if smoke:
        print("checked first", rows[:BATCH], flush=True)
        return
    photos = load_images("4klsdb", 256, 1024)
    latents = torch.cat([encode(model, x.cuda()).cpu() for x in photos.split(BATCH)])
    spread = latents.std((0, 2, 3), keepdim=True)
    index = torch.linspace(0, len(latents) - 1, 24).round().long()
    reference = read(NOISE / "4klsdb_1024_256_24_cuda" / BASE / "metrics.json")
    np.testing.assert_allclose(spread.flatten().numpy(), reference["deviation"], atol=1e-5, rtol=0)
    assert index.tolist() == reference["indices"]
    path = ARCHIVE / "noise.pt"
    torch.save(dict(levels=spread, latents=latents[index]), path)
    records[path.name] = digest(path)
    write_json(
        ARCHIVE / "manifest.json",
        dict(files=records, teacher=verify(BASE), source=previous["predicted"], rows=rows),
    )
    print("Teacher on 128 edits and 24 calibration images", flush=True)


def white(model: torch.nn.Module) -> dict:
    """Replay the standard 10% white jitter, including periodic gradients at 2, 4 and 8 pixels."""
    data = torch.load(ARCHIVE / "noise.pt", weights_only=True, map_location="cpu")
    code = data["latents"]
    draw = torch.randn(code.shape, generator=torch.Generator().manual_seed(9))
    clean = torch.cat([decode(model, x.cuda()).cpu() for x in code.split(BATCH)])
    result = {}
    for percent in (2, 10, 20):
        changed = code + draw * data["levels"] * (percent / 100)
        measured = []
        profiles = {p: [] for p in (2, 4, 8)}
        phases = {p: [] for p in profiles}
        for z, ref in zip(changed.split(BATCH), clean.split(BATCH), strict=True):
            actual = decode(model, z.cuda())
            source = ref.cuda()
            diff = actual - source
            measured.extend(metrics(source, actual)["psnr"])
            for p in profiles:
                profiles[p].append(gradient_profile(diff, p).cpu())
                phases[p].append(phase_profile(diff, p).cpu())
        result[str(percent)] = dict(
            psnr=measured,
            mean=float(np.mean(measured)),
            ratios={
                str(p): summarize(torch.cat(profiles[p]), torch.cat(phases[p]))["ratio"]
                for p in profiles
            },
        )
    return result


@torch.no_grad()
def compare(name: str, smoke: bool) -> None:
    """Test changes from each decoder's own clean response using the original 128 fixed images."""
    start = time.monotonic()
    evidence = verify(name)
    identity = read(ARCHIVE / "manifest.json")
    assert identity["teacher"] == verify(BASE)
    model = get_vae(name).eval().requires_grad_(False)
    modes = MODES[1:]
    changes = {k: [] for k in modes}
    detail = {k: [] for k in modes}
    for i in range(0, BATCH if smoke else 128, BATCH):
        data = torch.load(ARCHIVE / f"{i:03d}.pt", weights_only=True, mmap=True, map_location="cpu")
        raw, teacher = data["raw"], data["images"]
        clean = decode(model, raw["clean"].cuda())
        original = teacher["clean"].cuda()
        for mode in modes:
            actual = decode(model, raw[mode].cuda())
            target = teacher[mode].cuda()
            changes[mode].append(errors(actual, clean, target, original).cpu())
            delta = (actual - clean - (target - original)) * 255
            high = delta - lowpass(delta)
            detail[mode].extend(high.square().mean((1, 2, 3)).cpu().tolist())
    estimates = {k: summary(torch.cat(v).numpy()) for k, v in changes.items()}
    for key in modes:
        estimates[key]["detail_rmse"] = float(np.sqrt(np.mean(detail[key])))
    if name in (BASE, "0144", "0141"):
        record = read(OUTPUT / f"{name}.json")
        for key in modes:
            np.testing.assert_allclose(
                torch.cat(changes[key]).numpy(),
                record["values"][key]["errors"][: BATCH if smoke else 128],
                atol=2e-5,
                rtol=2e-5,
            )
    if smoke:
        print("first four matched", name, flush=True)
        return
    jitter = white(model)
    if name in (BASE, "0144", "0141"):
        known = read(NOISE / "4klsdb_1024_256_24_cuda" / name / "metrics.json")
        for level, items in jitter.items():
            previous = known["results"]["channel_" + level]
            np.testing.assert_allclose(items["mean"], previous["mean_psnr"], atol=1e-5)
    table = dict(
        noise_10=jitter["10"]["mean"],
        noise_8px=jitter["10"]["ratios"]["8"],
        noise_4px=jitter["10"]["ratios"]["4"],
        response_real=estimates["full"]["delta"],
        response_white=estimates["white_full"]["delta"],
        response_detail=estimates["full"]["detail_rmse"],
    )
    write_json(
        DEST / f"{name}.json",
        dict(
            name=name,
            weights=evidence,
            summary=table,
            results=estimates,
            errors={k: torch.cat(v).tolist() for k, v in changes.items()},
            detail=detail,
            jitter=jitter,
        ),
    )
    print(
        name,
        {k: round(v, 5) for k, v in table.items()},
        round(time.monotonic() - start, 1),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    if args.cache:
        cache(args.smoke)
    for name in args.models:
        compare(name, args.smoke)


if __name__ == "__main__":
    main()
