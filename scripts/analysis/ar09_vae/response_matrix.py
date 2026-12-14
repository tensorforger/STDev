"""Cross independently learned Imagenette generators with fixed local decoders."""

import argparse
import sys
import time
from pathlib import Path

import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, cache_file, decode, get_vae, write_json
from frozen_curve import payload, read
from frozen_generation import setup
from late_detail import energy, sample
from metrics import Evaluator, boundary
from prepare import weights_digest
from quick_report import paired_results
from response_controls import BASE, ROOT, START, TRIALS
from response_swap import folder

ENCODERS = (BASE, *TRIALS[1:])
DECODERS = (BASE, START, *TRIALS)
OUTPUT = ROOT / "matrix"


def quick(name: str) -> dict:
    return read(RESULTS / "quick" / name / "metrics.json")


def location(encoder: str, decoder: str) -> Path:
    return folder(decoder) if encoder == BASE else OUTPUT / encoder / decoder


@torch.no_grad()
def replay(encoder: str) -> None:
    start = time.monotonic()
    _, settings, _, point = setup(encoder, 5)
    latents, classes, result, dit = sample(encoder)
    assert dit == settings["dit"] and result == point
    reference = quick(BASE)
    for k in (
        "initial_sha256",
        "seed",
        "steps",
        "draw",
        "dataset_sha256",
        "batch",
        "sampling_seed",
        "shift",
        "ema",
        "euler_steps",
        "samples_seen",
        "hff",
        "samples",
    ):
        assert reference[k] == point[k]
    codes = payload(latents.cpu())
    for name in DECODERS:
        vae = get_vae(name).eval().requires_grad_(False)
        evaluator = Evaluator()
        images = []
        for z in latents.split(64):
            image = decode(vae, z)
            evaluator.update(image)
            images.append(image.mul(255).round().byte().permute(0, 2, 3, 1).cpu())
        destination = location(encoder, name)
        destination.mkdir(parents=True, exist_ok=True)
        record = evaluator.compute(classes.cuda(), destination / "features.pt")
        rendered = torch.cat(images).contiguous()
        record.update(boundary(rendered))
        record.update(
            **settings,
            decoder=name,
            weights=weights_digest(name),
            codes=codes,
            rgb=payload(rendered),
            high_power=float(energy(rendered)[:, -1].mean()),
            seconds=time.monotonic() - start,
        )
        if name == encoder:
            for k, tol in (("fid", 0.01), ("kid", 2e-5), ("class_accuracy", 0.0005)):
                assert abs(point[k] - record[k]) < tol, (name, k, point[k], record[k])
            torch.save(rendered[:128].clone(), destination / "first.pt")
        write_json(destination / "metrics.json", record)
        print(
            encoder,
            name,
            round(record["fid"], 5),
            round(1000 * record["kid"], 4),
            round(100 * record["class_accuracy"], 3),
            round(record["seconds"], 1),
            flush=True,
        )
        del evaluator, images, vae


def report() -> None:
    summary = {}
    groups = {d: {} for d in DECODERS}
    original = torch.load(cache_file(BASE), map_location="cpu", weights_only=True, mmap=True)
    for source in ENCODERS:
        entry = quick(source)
        rows = {}
        codes = torch.load(cache_file(source), map_location="cpu", weights_only=True, mmap=True)
        drift = (
            ((codes["validation"] - original["validation"]) / original["deviation"])
            .square()
            .mean()
            .sqrt()
        )
        for d in DECODERS:
            path = location(source, d)
            item = read(path / "metrics.json")
            assert item["source"] == weights_digest(source) and item["weights"] == weights_digest(d)
            if d == BASE:
                identity = item["codes"]
            assert item["codes"] == identity and item["parent"] == source
            rows[d] = {
                k: item[k]
                for k in ("fid", "kid", "class_accuracy", "codes", "dit", "boundary_vs_midpoint")
            }
            groups[d][source] = dict(points=[item], features=path / "features.pt")
        print(
            source,
            [round(r["fid"], 3) for r in rows.values()],
            round(float(drift), 5),
            entry["velocity_mse"]["validation"],
            flush=True,
        )
        summary[source] = dict(rows=rows, velocity=entry["velocity_mse"], drift=float(drift))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for d, records in groups.items():
        paired_results(records, BASE, f"decoder_{d}", OUTPUT)
    write_json(OUTPUT / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=("report", *ENCODERS[1:]))
    args = parser.parse_args()
    if args.encoder == "report":
        report()
    else:
        replay(args.encoder)
