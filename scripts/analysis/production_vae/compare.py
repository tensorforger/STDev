"""Audit deployed weights and compare decoders on the same codes, subjects and sampling draws."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import torch
from safetensors import safe_open

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY
from stdev.pipelines.vae.pins import check_bundle
from stdev.pipelines.vae.selection import selection
from stdev.training.run_paths import training_run_paths

ROOT = BENCHMARK_OUTPUTS_DIRECTORY / "steppe_vae"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def count_decoder_parameters(path: Path, total: int) -> int:
    """Count both independent teacher decoders or the single joint decoder from its header."""
    with safe_open(path, framework="pt", device="cpu") as source:
        counts = {key: math.prod(source.get_slice(key).get_shape()) for key in source.keys()}
    if sum(counts.values()) != total:
        raise ValueError(f"Incorrect parameter count in {path.name}")
    return sum(size for key, size in counts.items() if "decoder" in key.split("."))


def verify_encoders(teacher: Path, student: Path) -> int:
    """Compare every stored tensor in both frozen encoders against the deployed teacher."""
    total = 0
    with (
        safe_open(teacher, framework="pt", device="cpu") as source,
        safe_open(student, framework="pt", device="cpu") as trial,
    ):
        for branch in ("rgb", "alpha"):
            prefix = f"{branch}.encoder."
            target = f"{branch}_encoder."
            names = {name.removeprefix(prefix) for name in source.keys() if name.startswith(prefix)}
            actual = {name.removeprefix(target) for name in trial.keys() if name.startswith(target)}
            if not names or actual != names:
                raise ValueError(f"{student.name} changed the {branch} encoder layout")
            for key in names:
                if not torch.equal(source.get_tensor(prefix + key), trial.get_tensor(target + key)):
                    raise ValueError(f"{branch} encoder tensor changed in {student.name}: {key}")
            total += len(names)
    return total


def evaluation(record: dict) -> dict:
    """Look up the selected training evaluation and confirm the bundled step and digest."""
    chosen = selection(record["run"])
    if any(chosen[key] != value for key, value in record.items()):
        raise ValueError(f"Different weights in {record['run']}")
    directory = training_run_paths(record["run"]).root / "evaluations"
    folder = directory / f"step_{record['step']:09d}_{record['weights']}"
    return read(folder / "metrics.json")["quality"]


def replay(root: Path, reference: Path, modality: str, samples: int) -> list[dict]:
    """Pair the two 30-minute sample sets by seed, update count and SHA-256 of raw latents."""
    name = modality + "_replay.json"
    baseline, candidate = [read(folder / name) for folder in (reference, root)]
    rows = candidate["results"]
    if candidate["probe"] != baseline["probe"] or [r["seed"] for r in rows] != [910, 911]:
        raise ValueError(f"{root} has different {modality} generators")
    for first, second in zip(baseline["results"], rows, strict=True):
        if second["samples"] != samples or any(
            first[key] != second[key] for key in ("seed", "training_steps", "sha256", "samples")
        ):
            raise ValueError(f"{root} has different {modality} sampling draws")
    return rows


def compare(path: Path, teacher: Path) -> dict:
    """Consolidate the selected checkpoint, packaged model, native and generation checks."""
    root, reference = ROOT / path.stem, ROOT / teacher.stem
    settings = read(root / "settings.json")
    record = read(path.with_suffix(".json"))
    is_teacher = path == teacher
    weights = record["weights"]
    owner = weights["alpha" if is_teacher else "decoder"]
    check_bundle(owner["run"], path, record)
    if settings["sha256"] != record["sha256"] or settings["weights"] != weights:
        raise ValueError(f"Stale benchmarks for {path.name}")
    if (settings["dtype"], settings["sampler"], settings["hff"]) != (
        "bf16",
        "posterior mean",
        None,
    ):
        raise ValueError("Invalid benchmark settings")
    original = read(teacher.with_suffix(".json"))
    if any(original[key] != record[key] for key in ("center", "scale", "training")):
        raise ValueError("The normalization changed between decoders")
    if any(original["weights"][name] != weights[name] for name in ("alpha", "rgb")):
        raise ValueError("Different parents")
    frozen = verify_encoders(teacher, path) if not is_teacher else None
    original_scores = evaluation(owner)
    axis = read(root / "axis" / "metrics.json")["quality"]
    full = read(root / "full.json")
    native = full["metrics"]["native"]
    if (full["assets"], full["views"]) != (1686, 2):
        raise ValueError("Incomplete AR10 benchmark")
    for key, value in (axis | native).items():
        if key in original_scores and abs(value - original_scores[key]) > 1e-5:
            raise ValueError(f"{key} changed from checkpoint to bundle")
    rgb = replay(root, reference, "rgb", 3925)
    layers = replay(root, reference, "layer", 2368)
    speed = read(root / "speed.json")
    baseline = read(reference / "speed.json")
    if any(
        speed[key] != baseline[key] for key in ("device", "batch", "width", "height", "precision")
    ):
        raise ValueError("Incompatible speed measurements")
    decoder_parameters = count_decoder_parameters(path, record["parameters"])
    preview = read(root / "preview.json")
    if is_teacher:
        if not preview["replay_exact"] or preview["predictions"] != layers[0]["sha256"]:
            raise ValueError("Incomplete teacher trajectory")
    else:
        if preview["reference"] != read(reference / "preview.json")["sha256"]:
            raise ValueError("Stale preview reference")
        decoder = EXPORTS_DIRECTORY / preview["file"]
        manifest = read(decoder.with_suffix(".json"))
        check_bundle(owner["run"], decoder, manifest)
        if manifest["bundle_sha256"] != record["sha256"] or preview["sha256"] != manifest["sha256"]:
            raise ValueError("Different standalone decoder")
        if (
            decoder_parameters != preview["parameters"]
            or decoder_parameters != manifest["parameters"]
        ):
            raise ValueError("Standalone decoder and full model have different parameter counts")
    response = read(root / "responses.json")["results"]
    strokes = read(root / "strokes.json")
    result = dict(
        preset=record["preset"],
        run=owner["run"],
        weights=owner["weights"],
        step=owner["step"],
        rgb_parent=weights["rgb"]["run"],
        rgb_weights=weights["rgb"]["weights"],
        rgb_step=weights["rgb"]["step"],
        alpha_parent=weights["alpha"]["run"],
        alpha_weights=weights["alpha"]["weights"],
        alpha_step=weights["alpha"]["step"],
        file=path.name,
        sha256=record["sha256"],
        encoder_tensors_verified=frozen,
        decoder_parameters=decoder_parameters,
        full_parameters=record["parameters"],
        weights_mib=speed["weights_mib"],
        encode_ms=speed["encode"]["mean_ms"],
        decode_ms=speed["decode"]["mean_ms"],
        speedup=baseline["decode"]["mean_ms"] / speed["decode"]["mean_ms"],
        decode_peak_mib=speed["decode"]["peak_activation_mib"],
        rgb_patch_fid=axis["patch_fid"],
        rgb_psnr=axis["psnr"],
        composite_patch_fid=native["composite_patch_fid"],
        composite_psnr=native["composite_psnr"],
        alpha_mae=native["alpha_mae"],
        edge_mae=native["edge_mae"],
        aim_mae=full["metrics"]["aim"]["alpha_mae"],
        text_dice=strokes["text"]["128"]["thin_dice"],
        hidden_rgb_alpha_change=response["hidden_random"]["native"]["alpha_change"],
        noise_alpha_change=response["noise_10"]["native"]["alpha_change"],
        axis_nonopaque=original_scores["axis_nonopaque_bytes"],
        rgb_dit_fid=mean(item["fid"] for item in rgb),
        layer_dit_fid=mean(item["fid"] for item in layers),
        mask_dit_fid=mean(item["alpha_fid"] for item in layers),
        thumbnail_photo_psnr=preview.get("photos", {}).get("composite_psnr"),
        thumbnail_layer_psnr=preview.get("mosaics", {}).get("composite_psnr"),
        preview_final_psnr=preview.get("trajectory", {}).get("24", {}).get("composite_psnr"),
    )
    if any(isinstance(v, float) and not math.isfinite(v) for v in result.values()):
        raise ValueError(f"Nonfinite comparison for {path.name}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--teacher", default="steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors"
    )
    parser.add_argument("--students", nargs="*", default=[])
    args = parser.parse_args()
    teacher = EXPORTS_DIRECTORY / args.teacher
    names = [teacher, *(EXPORTS_DIRECTORY / file for file in args.students)]
    rows = [compare(path, teacher) for path in names]
    target = ROOT / "comparison.csv"
    with target.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    target.with_suffix(".tmp").replace(target)
    for row in rows:
        print(
            row["run"],
            row["weights"],
            row["step"],
            "encoder tensors",
            row["encoder_tensors_verified"],
            "decode ms",
            row["decode_ms"],
            "Axis",
            row["rgb_patch_fid"],
            "native",
            row["composite_patch_fid"],
        )
    print(target)


if __name__ == "__main__":
    main()
