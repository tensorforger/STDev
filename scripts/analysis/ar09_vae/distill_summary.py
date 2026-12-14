"""Audit decoder-only scores and record paired changes on identical generator outputs."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, EXPERIMENT, PREDICTIONS, ROOT, verify
from frozen_curve import ROOT as FROZEN
from frozen_curve import payload, read
from patch_effect import score
from quick_report import paired_results
from response_controls import ROOT as RESPONSES
from response_controls import directory, write_json
from response_spectrum import spectrum
from response_summary import FEATURES, omitted
from response_swap import interference

START = ("0133", "0141", "0143", "0144")
ENCODER_PARAMETERS = 34766656
REFERENCES = {
    "0133": "Local KVAE",
    "0141": "30 min WiT",
    "0143": "30 min wide WiT",
    "0144": "Frozen WiT",
}


def generation(name: str) -> Path:
    if name in START[:3]:
        return FROZEN / "generation" / "05min" / name
    return (RESPONSES if name == "0144" else ROOT) / "generation" / name


def steppe(name: str) -> Path:
    if name == BASE:
        return EXPERIMENT.output / "benchmark"
    if name in START[:3]:
        return FROZEN / "steppe" / name
    return (RESPONSES if name == "0144" else ROOT) / "steppe" / name


def trajectory(name: str) -> dict:
    training = read(directory(name) / "train.json")
    record = read(directory(name) / "benchmark" / "metrics.json")
    config = record["settings"]
    assert (
        config["num_samples"] == 1000
        and not config["hff"]
        and config["sampler"] == "posterior mean"
    )
    assert config["weights"] == "model.pt" and config["dtype"] == "torch.bfloat16"
    reconstruction = record["quality"]
    ms = record["speed"]["decode"]
    upscale = read(steppe(name) / "metrics.json")
    settings = upscale["settings"]
    benchmark = upscale["quality"]
    dit = read(generation(name) / "metrics.json")
    original = read(generation(BASE) / "metrics.json")
    keys = (
        "codes",
        "source",
        "parent",
        "minute",
        "dit",
        "steps",
        "seed",
        "ema",
        "sampling_seed",
        "shift",
        "euler_steps",
        "samples",
    )
    assert all(dit[k] == original[k] for k in keys)
    assert dit["samples"] == 3925 and dit["steps"] == 15136 and dit["ema"] == 0.999
    assert (
        settings["decoder"] == name and settings["vae"] == BASE and settings["num_samples"] == 1000
    )
    assert (
        settings["minute"],
        settings["steps"],
        settings["seed"],
        settings["shift"],
        settings["temperature"],
    ) == (120, 30, 0, 2, 1) and not settings["hff"]
    reference = read(PREDICTIONS / "0133.json")
    assert settings["weights"] == reference["settings"]["weights"]
    if name != BASE:
        assert (
            settings.get("reference_predictions", settings.get("predictions"))
            == reference["sha256"]
        )
    params = record["parameters"] - ENCODER_PARAMETERS
    if name not in START:
        assert settings["verification"] == dit["verification"]
        assert training["final_encoder"] == dit["verification"]["encoder"]
        assert training["final_decoder"] == dit["verification"]["decoder"]
        assert training["parameters"][:2] == [ENCODER_PARAMETERS, params]
    row = dict(
        name=name,
        architecture=REFERENCES.get(name, training.get("architecture")),
        decoder_parameters=params,
        encoder="0133",
        parent=training.get("parent"),
        scratch=training.get("scratch"),
        seconds=training["seconds"],
        steps=training["steps"],
        images_per_second=(training["steps"] * (4 if name == BASE else 16) / training["seconds"]),
        **reconstruction,
        ms=ms["latency_ms_mean"],
        p95_ms=ms["latency_ms_p95"],
        peak_mb=ms["peak_vram_mb"],
        **{
            "steppe_" + key: benchmark[key]
            for key in ("patch_fid", "psnr", "fid", "low_res_mse", "chroma_ciede2000")
        },
        **{"dit_" + key: dit[key] for key in ("fid", "kid", "class_accuracy", "boundary_ratio")},
    )
    if name not in START:
        row.update(
            {
                key: training[key]
                for key in ("generated", "feature", "detail", "gram", "pairs", "lr", "seed")
            }
        )
    if "comparison" in training:
        row["comparison"] = f"{training['comparison']:04d}"
    if "teacher_crops" in training:
        row["teacher_crops"] = training["teacher_crops"]
        row["final_feature_weight"] = training["final_feature_weight"]
    for section in ("preview", "probe", "spectrum", "noise"):
        path = (
            ROOT / section / (name + ".json")
            if section != "preview"
            else ROOT / section / name / "metrics.json"
        )
        if not path.exists():
            continue
        data = read(path)
        if section == "spectrum":
            row.update(
                dit_finest_power=data["power"][-1],
                dit_finest_cosine=data["correlation"][-1],
                dit_detail_rmse=data["spatial"]["detail_error"],
            )
        if section == "probe":
            row.update(
                {
                    mode + "_r2_" + str(i): value
                    for mode, values in data["summary"].items()
                    for i, value in enumerate(values)
                }
            )
        if section == "preview":
            row.update(
                profiled_ms=data["times"]["raw"]["mean"], graph_ms=data["times"]["replay"]["mean"]
            )
            if name != BASE:
                for stage, values in data["stages"].items():
                    row["preview256_" + stage] = float(np.mean(values["thumbnail"]))
                    row["preview1024_" + stage] = float(np.mean(values["full"]))
                    if values["change_error"]:
                        row["preview_change_" + stage] = float(np.mean(values["change_error"]))
        if section == "noise":
            row.update(data["summary"])
    return row


def summary() -> None:
    complete = [
        p.parent.name
        for p in sorted((ROOT / "steppe").glob("*/metrics.json"))
        if p.parent.name not in START
    ]
    rows = [trajectory(name) for name in [*START, *complete]]
    path = ROOT / "scores.csv"
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(ROOT / "scores.json", {row["name"]: row for row in rows})
    print("decoder M   steps   ms   reconstruction/PSNR/FID   Steppe/PSNR    DiT/KID/class")
    for row in rows:
        print(
            row["name"],
            f"{row['decoder_parameters'] / 1e6:6.3f}",
            row["steps"],
            *[
                f"{row[key]:.4f}"
                for key in (
                    "ms",
                    "patch_fid",
                    "psnr",
                    "fid",
                    "steppe_patch_fid",
                    "steppe_psnr",
                    "dit_fid",
                    "dit_kid",
                    "dit_class_accuracy",
                )
            ],
        )


def detail(name: str) -> None:
    photos = []
    for decoder in (BASE, name):
        folder = generation(decoder)
        values = torch.from_numpy(np.load(folder / "samples.npy", mmap_mode="c"))
        assert payload(values) == read(folder / "metrics.json")["rgb"]
        photos.append(values)
    result = spectrum(*photos)
    result["spatial"] = interference(*photos)
    write_json(ROOT / "spectrum" / (name + ".json"), result)
    print(
        name,
        result["power"][-1],
        result["correlation"][-1],
        result["spatial"]["detail_error"],
        flush=True,
    )


def differences(names: list[str]) -> None:
    reference = names[0]
    groups = {
        name: dict(
            features=generation(name) / "features.pt",
            points=[read(generation(name) / "metrics.json")],
        )
        for name in names
    }
    paired_results(groups, reference, "fixed_dit", ROOT / "comparisons")
    results = {}
    for name in names:
        path = FEATURES / ("0133_120.json" if name == BASE else f"0133_{name}_120.json")
        record = read(path) if path.exists() else score(f"0133_{name}", 120, steppe(name))
        assert abs(record["full"] - trajectory(name)["steppe_patch_fid"]) < 1e-5
        if name == reference:
            base = record
            continue
        comparison = omitted(base, record)
        results[name] = comparison
        print(
            name,
            "Steppe delta vs",
            reference,
            comparison["difference"],
            comparison["se"],
            flush=True,
        )
    write_json(
        ROOT / "comparisons" / f"steppe_vs_{reference}.json",
        dict(reference=reference, paired=results),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", nargs="+")
    parser.add_argument("--detail", nargs="+")
    parser.add_argument("--verify", nargs="+")
    args = parser.parse_args()
    for name in args.verify or []:
        print(name, verify(name))
    for name in args.detail or []:
        detail(name)
    if args.compare:
        differences(args.compare)
    if not (args.verify or args.detail or args.compare):
        summary()


if __name__ == "__main__":
    main()
