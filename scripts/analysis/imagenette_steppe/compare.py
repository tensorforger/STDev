"""Check matched Steppe budgets and quantify sensitivity to the validation images."""

import argparse
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
from imagenette_dit import OUTPUT as DIT
from imagenette_steppe import CACHE, OUTPUT, UPDATES, VAES, check_matches, write_json
from patch_effect import distance, moments, omitted

PAIR = ("steppe_teacher", "flux2")


def paired() -> None:
    """Delete the same 157 photos from all three sets in each of 25 jackknife groups."""
    groups = np.random.default_rng(12345).permutation(3925).reshape(25, -1)
    real = load_file(CACHE / "inception.safetensors")["real"]
    samples = [
        load_file(OUTPUT / name / "upscaled_features.safetensors")["features"] for name in PAIR
    ]
    assert all(item.shape == (3925, 2048) for item in [real, *samples])
    estimates = []
    parts = [omitted(x.unsqueeze(1), groups, False) for x in [real, *samples]]
    for reference, first, second in zip(*parts, strict=True):
        estimates.append([distance(reference, first), distance(reference, second)])
    for name, value in zip(PAIR, estimates[0], strict=True):
        assert abs(value - json.loads((OUTPUT / name / "metrics.json").read_text())["fid"]) < 1e-5
    delta = np.subtract(*np.asarray(estimates).T)
    result = dict(
        names=PAIR,
        seed=12345,
        paired_fid=estimates,
        delta=delta[0],
        standard_error=float(delta[1:].std() * np.sqrt(len(groups) - 1)),
        minimum=delta[1:].min(),
        maximum=delta[1:].max(),
    )
    write_json(OUTPUT / "paired.json", result)
    print({k: v for k, v in result.items() if k != "paired_fid"})


def summary() -> None:
    truth = torch.tensor(
        json.loads((CACHE / "manifest.json").read_text())["splits"]["val"]["labels"]
    )
    real = moments(load_file(CACHE / "inception.safetensors")["real"].unsqueeze(1))
    rows = []
    for name, entry in VAES.items():
        directory = OUTPUT / name
        row = json.loads((directory / "metrics.json").read_text())
        training = json.loads((OUTPUT / row["encoder"] / "train.json").read_text())
        check_matches(OUTPUT, training)
        assert row["updates"] == UPDATES and row["samples"] == len(truth)
        data = load_file(directory / "upscaled_features.safetensors")
        assert torch.equal(data["labels"], truth) and data["features"].shape == (3925, 2048)
        replay = distance(real, moments(data["features"].unsqueeze(1)))
        assert abs(replay - row["fid"]) < 1e-5, (name, replay, row["fid"])
        previous = json.loads((DIT / name / "metrics.json").read_text())
        rows.append(
            dict(
                **row,
                label=entry.label,
                width=training["statistics"]["width"],
                oracle=previous["roundtrip"]["fid"],
                dit=previous["generation"]["fid"],
            )
        )
    rows.sort(key=lambda row: row["fid"])
    table = [
        "| VAE | Width | Steppe FID ↓ | KID × 1,000 ↓ | Roundtrip FID ↓ | DiT FID ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        table.append(
            f"| {row['label']} | {row['width']} | {row['fid']:.3f} | {row['kid'] * 1000:.3f} | {row['oracle']:.3f} | {row['dit']:.2f} |"
        )
    write_json(OUTPUT / "results.json", dict(results=rows))
    (OUTPUT / "summary.md").write_text("\n".join(table) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired", action="store_true")
    torch.set_num_threads(8)
    if parser.parse_args().paired:
        paired()
    else:
        summary()


if __name__ == "__main__":
    main()
