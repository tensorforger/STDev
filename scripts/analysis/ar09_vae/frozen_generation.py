"""Evaluate alternate WiT decoders on the same saved Imagenette DiTs for each frozen encoder."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import (
    RESULTS,
    VALIDATION,
    cache_file,
    decode,
    encode,
    get_vae,
    labels,
    pixels,
    rgb,
    write_json,
)
from dit import DiT
from edges import measure
from frozen_curve import IMAGES, PAIRS, ROOT, payload, read, verify
from late_detail import channel_detail, energy
from metrics import Evaluator, boundary, save_sheet
from prepare import weights_digest
from quick_report import paired_results
from train import generate

LONG = RESULTS / "comparisons" / "flux2-kvae-0075-0082-seed911" / "kvae"
OUTPUT = ROOT / "generation"


def setup(parent: str, minute: int) -> tuple[Path, dict, dict, dict]:
    """Cross-check the DiT checkpoint with its original VAE and cached normalization."""
    assert minute == 5 or (minute == 30 and parent == "kvae")
    folder = LONG if minute == 30 else RESULTS / "quick" / parent
    original = read(folder / "metrics.json")
    point = original if minute == 5 else original["points"][-1]
    assert original["vae"] == parent and original["ema"] == 0.999 and original["euler_steps"] == 24
    assert point["samples"] == 3925 and point["sampling_seed"] == 810 and point["shift"] == 1
    assert (original["seed"], point["steps"]) == ((910, 15136) if minute == 5 else (911, 87104))
    cached = torch.load(cache_file(parent), mmap=True, weights_only=True, map_location="cpu")
    assert weights_digest(parent) == cached["weights_sha256"] and cached["vae"] == parent
    if minute == 5:
        assert original["weights_sha256"] == cached["weights_sha256"]
        assert original["dataset_sha256"] == cached["dataset_sha256"]
    path = folder / f"{minute:02d}min.pt"
    with path.open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = dict(
        dit=identity,
        source=cached["weights_sha256"],
        parent=parent,
        minute=minute,
        seed=original["seed"],
        steps=point["steps"],
        training_seconds=point["training_seconds"],
        sampling_seed=810,
        shift=1,
        ema=0.999,
        euler_steps=24,
        hff=False,
    )
    return path, settings, cached, point


@torch.no_grad()
def replay(parent: str, minute: int, check: bool) -> None:
    start = time.monotonic()
    path, settings, cached, point = setup(parent, minute)
    model = DiT().eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    targets = labels(VALIDATION)
    classes = targets[torch.randperm(len(targets), generator=torch.Generator().manual_seed(710))]
    if minute == 30:
        np.testing.assert_array_equal(classes.numpy(), np.load(LONG / "labels.npy"))
    if check:
        print(parent, minute, settings["dit"], point["fid"], flush=True)
        return
    latents = (
        generate(model.cuda(), classes.cuda(), 810) * cached["deviation"].cuda()
        + cached["center"].cuda()
    )
    assert latents.shape == (3925, 32, 16, 16) and latents.isfinite().all()
    settings["codes"] = payload(latents.cpu())
    validation = rgb(pixels(VALIDATION)[0, :64])
    for name in (parent, *PAIRS[parent]):
        identity = verify(name) if name != parent else dict(weights=settings["source"])
        vae = get_vae(name).eval().requires_grad_(False)
        test = encode(vae, validation).cpu()
        torch.testing.assert_close(test, cached["validation"][:64], atol=0, rtol=0)
        destination = OUTPUT / f"{minute:02d}min" / name
        destination.mkdir(parents=True, exist_ok=True)
        evaluator = Evaluator()
        images = []
        for codes in latents.split(64):
            decoded = decode(vae, codes)
            evaluator.update(decoded)
            images.append(decoded.mul(255).round().byte().permute(0, 2, 3, 1))
        rendered = torch.cat(images).cpu().contiguous()
        record = evaluator.compute(classes.cuda(), destination / "features.pt")
        record.update(boundary(rendered))
        record.update(
            **settings,
            vae=name,
            weights=identity["weights"],
            rgb=payload(rendered),
            validation=payload(test),
            power=energy(rendered).tolist(),
            coherent_jumps=measure(rendered.numpy()),
        )
        if name == parent:
            for key, limit in (
                ("fid", 0.01),
                ("kid", 2e-5),
                ("class_accuracy", 0.0005),
                ("boundary_vs_midpoint", 0.0001),
            ):
                assert abs(record[key] - point[key]) < limit, (key, record[key], point[key])
            if minute == 30:
                np.testing.assert_array_equal(
                    rendered.numpy(), np.load(LONG / "samples.npy", mmap_mode="r")
                )
        np.save(destination / "samples.npy", rendered.numpy())
        write_json(destination / "metrics.json", record)
        save_sheet(
            IMAGES / f"{name}-{minute:02d}min.png",
            rendered,
            classes,
            f"{parent} DiT {minute} min  /  {name} decoder  /  FID {record['fid']:.2f}",
        )
        print(
            name,
            minute,
            record["fid"],
            record["class_accuracy"],
            record["coherent_jumps"]["excess"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
        del evaluator, vae, images


def report(parent: str, minute: int) -> None:
    root = OUTPUT / f"{minute:02d}min"
    _, settings, _, point = setup(parent, minute)
    rows = {}
    ratios = {}
    for name in (parent, *PAIRS[parent]):
        record = read(root / name / "metrics.json")
        assert all(record[key] == val for key, val in settings.items())
        assert record["weights"] == weights_digest(name)
        if name == parent:
            reference = record
            assert abs(reference["fid"] - point["fid"]) < 0.01
        for key in ("dit", "codes", "samples", "validation"):
            assert reference[key] == record[key]
        ratios[name] = channel_detail(
            torch.tensor(record["power"], dtype=torch.double),
            torch.tensor(reference["power"], dtype=torch.double),
        )
        rows[name] = dict(points=[record], features=root / name / "features.pt")
        print(
            name,
            minute,
            "FID",
            round(record["fid"], 4),
            "high band vs parent",
            round(ratios[name]["bands"][-1], 4),
            flush=True,
        )
    write_json(root / f"detail_{parent}.json", ratios)
    paired_results(rows, parent, "paired", root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=PAIRS)
    parser.add_argument("minute", type=int, choices=(5, 30))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.parent, args.minute)
    else:
        replay(args.parent, args.minute, args.check)


if __name__ == "__main__":
    main()
