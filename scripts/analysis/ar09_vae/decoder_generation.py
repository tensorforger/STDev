"""Evaluate alternate decoders under the original DiT after checking the exact frozen encoder."""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from stdev.paths import DEV_DIRECTORY, RESEARCH_DIRECTORY, research_run_directory

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, decode, get_vae, write_json
from continuation import TRIALS, checkpoint
from edges import measure
from late_detail import ROOT, channel_detail, energy, sample
from metrics import Evaluator, boundary, save_sheet
from prepare import weights_digest
from quick_report import paired_results

PANELS = DEV_DIRECTORY / "ar09_vae" / "images" / "fixed"


@dataclass(frozen=True)
class Study:
    """A fixed DiT, a matched decoder control and its ablations."""

    names: tuple[str, ...]
    output: Path

    @property
    def parent(self) -> str:
        return self.names[0]

    @property
    def control(self) -> str:
        return self.names[1]


STUDIES = {
    "0131": Study(("0131", "lateFixed", "lateFixedP", "lateFixedRatio"), ROOT / "frozen_encoder"),
    "0130": Study(
        ("0130", "baseline", "relative", "texture", "texture_relative"), ROOT / "frozen_0130"
    ),
}


def verify(name: str, study: Study) -> str:
    """Check all encoder tensors before sharing a DiT or its normalization."""
    if study.parent == "0130":
        from steppe_decoder import decoder

        _, signature = decoder("parent" if name == study.parent else name, "cpu")
        return signature
    path = research_run_directory("ar09_vae", f"run_{study.parent}") / "checkpoints" / "model.pt"
    base = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    identity = weights_digest(name)
    if name == study.parent:
        candidate = base
    else:
        assert TRIALS[name].startswith("decoder_")
        candidate = torch.load(checkpoint(name), weights_only=True, map_location="cpu", mmap=True)
        assert base.keys() == candidate.keys()
    encoder_keys = [k for k in base if k.startswith("encoder.")]
    assert encoder_keys and all(k.startswith(("encoder.", "decoder.")) for k in base)
    for k in encoder_keys:
        assert candidate[k].dtype == base[k].dtype and torch.equal(candidate[k], base[k])
    if name != study.parent:
        assert any(not torch.equal(candidate[k], base[k]) for k in base if k.startswith("decoder."))
    return identity


@torch.no_grad()
def evaluate(name: str, study: Study) -> None:
    """Use exactly the original 3,925 sample draws and measure decoded image quality."""
    identity = verify(name, study)
    latents, classes, original, weights = sample(study.parent)
    destination = study.output / name
    destination.mkdir(parents=True, exist_ok=True)
    assert (
        original["steps"] == 15136 and original["samples"] == len(latents) == len(classes) == 3925
    )
    if study.parent == "0130":
        from steppe_decoder import decoder

        vae, signature = decoder("parent" if name == study.parent else name)
        assert signature == identity
    else:
        vae = get_vae(name).eval().requires_grad_(False)
    evaluator = Evaluator()
    batches = []
    for codes in latents.split(64):
        pixels = decode(vae, codes)
        evaluator.update(pixels)
        batches.append(pixels.mul(255).round().byte().permute(0, 2, 3, 1))
    rendered = torch.cat(batches).cpu().contiguous()
    record = evaluator.compute(classes.cuda(), destination / "05min_features.pt")
    record.update(boundary(rendered))
    events = measure(rendered.numpy())
    record["coherent_jumps"] = events
    record.update(
        vae=name,
        weights=identity,
        dit=weights,
        codes=hashlib.sha256(latents.cpu().contiguous().numpy()).hexdigest(),
        power=energy(rendered).tolist(),
    )
    write_json(destination / "metrics.json", record)
    print(name, record["fid"], record["class_accuracy"], events["excess"], flush=True)
    if name == study.parent:
        check = {
            key: abs(record[key] - original[key])
            for key in ["fid", "class_accuracy", "kid", "boundary_vs_midpoint"]
        }
        print("Reference replay differences", check, flush=True)
        assert check["fid"] < 0.01 and check["kid"] < 2e-5 and check["class_accuracy"] < 0.0005
        assert (
            check["boundary_vs_midpoint"] < 0.0001
            and abs(events["excess"] - original["coherent_jumps"]["excess"]) < 0.00005
        )
    save_sheet(
        PANELS / f"{name}.png",
        rendered,
        classes,
        f"Same {study.parent} DiT  /  {name} decoder  /  FID {record['fid']:.2f}",
    )


def report(study: Study) -> None:
    data = {}
    rows = {}
    original = json.loads((RESULTS / "quick" / study.parent / "metrics.json").read_text())
    for name in study.names:
        record = json.loads((study.output / name / "metrics.json").read_text())
        assert record["weights"] == verify(name, study) and record["samples"] == 3925
        if name == study.parent:
            reference = record
            assert (
                abs(record["fid"] - original["fid"]) < 0.01
                and abs(record["kid"] - original["kid"]) < 2e-5
            )
        assert reference["codes"] == record["codes"] and reference["dit"] == record["dit"]
        if name == study.control:
            control = record
        source = reference if name == study.parent else control
        ratio = channel_detail(
            torch.tensor(record["power"], dtype=torch.double),
            torch.tensor(source["power"], dtype=torch.double),
        )
        data[name] = dict(points=[record], features=study.output / name / "05min_features.pt")
        row = dict(
            fid=record["fid"],
            kid_micro=record["kid"] * 1e6,
            accuracy=100 * record["class_accuracy"],
            jumps=100 * record["coherent_jumps"]["excess"],
            boundary=record["boundary_vs_midpoint"],
        )
        print(name, *np.round(list(row.values()), 5), "power ratio", np.round(ratio["bands"], 5))
        rows[name] = dict(**row, power=ratio)
    paired_results(data, study.parent, "fixed", destination=study.output)
    paired_results(data, study.control, "fixed", destination=study.output)
    write_json(study.output / "comparison.json", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--parent", choices=STUDIES, default="0131")
    args = parser.parse_args()
    study = STUDIES[args.parent]
    if args.report_only:
        report(study)
        return
    assert args.names
    for name in args.names:
        assert name in study.names
        if args.check:
            print(name, verify(name, study))
        else:
            evaluate(name, study)


if __name__ == "__main__":
    main()
