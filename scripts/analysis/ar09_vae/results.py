"""Combine complete AR09 runs, Axis metrics and independent robustness measurements."""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

ANALYSIS = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae"
PHASE = RESEARCH_DIRECTORY / "ar09_vae"
NOISE = ANALYSIS / "noise"


def configuration(name: str) -> dict:
    """Read literal settings without executing the run."""
    text = (PHASE / "runs" / f"run_{name}.py").read_text()
    constants = {}
    for statement in ast.parse(text).body:
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Constant):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = statement.value.value
    if "cosine_basis" in text:
        if "self.synthesis" in text:
            group = "blended DCT"
        elif "bank[[0, 22, 28]]" in text:
            group = "AC only"
        elif "lapped RGB analysis" in text:
            group = "lapped DCT"
        else:
            group = "DCT"
    else:
        group = "no DCT"
    initialization = "random"
    if "def initialize_pyramid(" in text:
        initialization = "pyramid quadratic" if ", SEED, True)" in text else "pyramid linear"
    if "FROZEN_ENCODER" in constants:
        initialization = f"Frozen {constants['FROZEN_ENCODER']} encoder and random WiT decoder"
    if "class Hybrid(" in text:
        initialization = f"FLUX.2 {constants['LOCAL_COMPONENT']} only"
    if "class LocalKVAE(" in text:
        initialization = "KVAE-2D-3.0"
    if "class LocalFlux(" in text and "model = LocalFlux(pretrained=False)" not in text:
        initialization = "FLUX.2 full" if "moments_full.pt" in text else "FLUX.2 small"
    continuation = "class ResponseBatches(" in text
    if continuation:
        initialization = "Local 0133 encoder and trained 0141 decoder"
    return dict(
        group=group,
        initialization=initialization,
        architecture=(
            "LocalPair"
            if continuation
            else "FrozenPair"
            if "FROZEN_ENCODER" in constants
            else "Hybrid"
            if "class Hybrid(" in text
            else "LocalFlux"
            if "class LocalFlux(" in text
            else "LocalKVAE"
            if "class LocalKVAE(" in text
            else "Pyramid"
            if "class Pyramid(" in text
            else "custom"
        ),
        screened=continuation or "class ScreenedCrops(" in text or "FROZEN_ENCODER" in constants,
        seed=constants.get("SEED"),
        batch=constants.get("BATCH"),
        crop=constants.get("SIZE"),
        learning_rate=constants.get("LEARNING_RATE"),
        kl_weight=constants.get("KL_WEIGHT"),
    )


def quality(path: Path) -> dict:
    data = json.loads(path.read_text())
    settings = data["settings"]
    assert settings["num_samples"] == 1000
    speed = data["speed"]
    row = dict(
        sampler=settings.get("sampler", "posterior mean"),
        hff=settings.get("hff"),
        parameters=data.get("parameters"),
        **data["quality"],
    )
    for stage in ("encode", "decode"):
        for key in ("latency_ms_mean", "latency_ms_p95", "peak_vram_mb"):
            row[f"{stage}_{key}"] = speed[stage][key]
    return row


def diagnostics(name: str) -> dict:
    result = {}
    generation = RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "learnability"
    full = generation / name / "metrics.json"
    short = generation / "quick" / name / "metrics.json"
    replay = ANALYSIS / "frozen_decoders" / "generation" / "05min" / name / "metrics.json"
    if (
        replay.exists()
        and name.isdigit()
        and "FROZEN_ENCODER" in (PHASE / "runs" / f"run_{name}.py").read_text()
    ):
        short = replay
        result["dit_source"] = "fixed parent replay"
    response = ANALYSIS / "responses" / "generation" / name / "metrics.json"
    if response.exists():
        transfer = json.loads(response.read_text())
        assert transfer["parent"] == "0133" and transfer["steps"] == 15136
        result["dit_fixed_0133_fid"] = transfer["fid"]
        if name == "0144":
            short = response
            result["dit_source"] = "fixed 0133 replay"
        else:
            result["dit_source"] = "retrained DiT"
        folder = response.parents[2]
        fixed = folder / "steppe" / name / "metrics.json"
        paired = folder / "conditioned" / name / "metrics.json" if name != "0144" else fixed
        for key, path in (("fixed", fixed), ("paired", paired)):
            if path.exists():
                replayed = json.loads(path.read_text())
                assert (
                    replayed["settings"]["vae"] == "0133" and replayed["settings"]["minute"] == 120
                )
                result[f"steppe_0133_{key}_patch_fid"] = replayed["quality"]["patch_fid"]
                result[f"steppe_0133_{key}_psnr"] = replayed["quality"]["psnr"]
        posterior = folder / "sampling" / f"{name}.json"
        if posterior.exists():
            measured = json.loads(posterior.read_text())
            named_hash = hashlib.sha256(name.encode() + bytes.fromhex(measured["weights"]))
            assert named_hash.hexdigest() == transfer["weights"] and len(measured["names"]) == 1000
            result["native_sample_psnr"] = measured["comparisons"]["native"]
            result["restored_sample_psnr"] = measured["quality"]["psnr"]
            result["restored_sample_patch_fid"] = measured["quality"]["patch_fid"]
    if full.exists() or short.exists():
        point = (
            json.loads(full.read_text())["points"][0]
            if full.exists()
            else json.loads(short.read_text())
        )
        assert point["steps"] == 15136 and point["samples"] == 3925
        result.update(
            dit_fid_5min=point["fid"],
            dit_kid_5min=point["kid"],
            dit_accuracy_5min=point["class_accuracy"],
            dit_seconds=point["training_seconds"],
            dit_steps=point["steps"],
            dit_jump_excess_5min=point.get("coherent_jumps", {}).get("excess"),
        )
    latent_probe = generation / name / "latent_probe.json"
    if latent_probe.exists():
        probe = json.loads(latent_probe.read_text())
        result["imagenette_ridge"] = probe["class_mean_std"]
    distribution = generation / name / "distribution.json"
    if distribution.exists():
        stats = json.loads(distribution.read_text())
        result["dit_tail3"] = sum(stats["per_channel"]["tail3"]) / 32
        result["dit_adjacent"] = stats["adjacent"]
    transfer = generation / name / "linear_to_flux2.json"
    if transfer.exists():
        stats = json.loads(transfer.read_text())
        result["linear_to_flux2"] = stats["total_r2"]
        result["transferred_ridge"] = stats["transferred_accuracy"]
        result["finest_energy"] = stats["band_energy"][0]
    kvae_transfer = generation / name / "linear_to_kvae.json"
    if kvae_transfer.exists():
        stats = json.loads(kvae_transfer.read_text())
        result["linear_to_kvae"] = stats["total_r2"]
        result["kvae_transferred_ridge"] = stats["transferred_accuracy"]
    relationships = generation / name / "relations.json"
    if relationships.exists():
        stats = json.loads(relationships.read_text())
        for teacher, values in stats.items():
            result[f"{teacher}_similarity_correlation"] = values["correlation"]
    folder = NOISE / "4klsdb_1024_256_24_cuda" / name
    if (folder / "metrics.json").exists():
        data = json.loads((folder / "metrics.json").read_text())
        for mode in ("mean_10", "channel_10", "channel_smooth", "residual"):
            row = data["results"][mode]
            result[f"{mode}_db"] = row["mean_psnr"]
            result[f"{mode}_p99_delta"] = row["p99_delta"]
        seams = data.get("seams", {})
        if not seams and (folder / "profile.json").exists():
            seams = json.loads((folder / "profile.json").read_text())
        for mode in ("channel_2", "channel_10", "residual"):
            if mode in seams:
                result[f"{mode}_boundary_ratio"] = seams[mode]["ratio"]
                result[f"{mode}_phase_ratio"] = seams[mode]["max_min"]
                result[f"{mode}_pixel_ratio"] = seams[mode].get("pixel_max_min")
    edges = NOISE / "edges"
    if (edges / f"{name}_crops.json").exists():
        data = json.loads((edges / f"{name}_crops.json").read_text())
        row = data["contrast_1.0_noise_10"]
        result.update(
            flat_rms=row["flat"],
            edge_rms=row["edge"],
            gray_rms=data["contrast_0.0_noise_10"]["rms"],
            edge_energy=row["fraction"],
            incremental_shift_r2=row.get("incremental_edge_r2"),
        )
    if (edges / f"{name}_posterior.json").exists():
        data = json.loads((edges / f"{name}_posterior.json").read_text())
        result["posterior_relative_median"] = data["relative_median"]
    probe = ANALYSIS / f"probe_{name}_64_cpu.json"
    if probe.exists():
        data = json.loads(probe.read_text())
        for key in (
            "effective_rank",
            "unscaled_std_ratio",
            "linear_r2",
            "whitened_r2",
            "aligned_cosine",
            "shift_1",
        ):
            result[key] = data[key]
    return result


def max_trainable(training: dict) -> int:
    """Count all groups active at the end of the continuation."""
    return sum(training["parameters"]) if training["unfreeze"] else training["parameters"][0]


def records(minutes: int, *, frozen: bool = False) -> list[dict]:
    base = BENCHMARK_OUTPUTS_DIRECTORY / "vae_roundtrip_axis_v1_1k"
    rows = []
    for name in ("flux2", "flux2_small", "kvae"):
        path = base / name / "metrics.json"
        if path.exists():
            rows.append(dict(name=name, group="reference", **quality(path), **diagnostics(name)))
    references = ("0133", "0141") if minutes == 60 else ("0133",) if frozen else ()
    for name in references:
        source = (
            RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / f"run_{name}" / "benchmark" / "metrics.json"
        )
        if source.exists():
            rows.append(dict(name=name, group="reference", **quality(source), **diagnostics(name)))
    for path in sorted(
        (RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae").glob("run_*/benchmark/metrics.json")
    ):
        run = path.parents[1]
        name = run.name.removeprefix("run_")
        if not name.isdigit():
            continue
        training = json.loads((run / "train.json").read_text())
        if "initial_encoder" in training and "generated" in training:
            continue
        if ("encoder_sha256" in training and "decoder_parameters" in training) != frozen:
            continue
        if not minutes * 60 <= training["seconds"] < minutes * 60 + 5:
            continue
        details = configuration(name)
        if details["architecture"] == "LocalPair":
            details.update(
                parent=training["parent"],
                auxiliary=training["auxiliary"],
                gradual=training["unfreeze"],
                learning_rate=training["learning_rates"][0],
                trainable_parameters=max_trainable(training),
            )
        if frozen:
            details.update(
                frozen_encoder=training["encoder"],
                trainable_parameters=training["decoder_parameters"],
                global_encoder=training["encoder"] == "kvae",
            )
        rows.append(
            dict(
                name=name,
                **details,
                steps=training["steps"],
                seconds=training["seconds"],
                samples=training["samples"],
                **quality(path),
                **diagnostics(name),
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--all", action="store_true", help="Include transform experiments in the printed ranking"
    )
    parser.add_argument(
        "--frozen", action="store_true", help="Separate decoder-only runs from joint training"
    )
    args = parser.parse_args()
    rows = records(args.minutes, frozen=args.frozen)
    assert rows
    ANALYSIS.mkdir(exist_ok=True, parents=True)
    prefix = "frozen_" if args.frozen else ""
    path = ANALYSIS / f"results_{prefix}{args.minutes}min.csv"
    with path.open("w", newline="") as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(path, len(rows), "rows")
    print("model patch_fid psnr channel_dB G2 G10 flat gray edge_fraction shift_R2 DiT_5min_fid")
    fields = [
        "patch_fid",
        "psnr",
        "channel_10_db",
        "channel_2_boundary_ratio",
        "channel_10_boundary_ratio",
        "flat_rms",
        "gray_rms",
        "edge_energy",
        "incremental_shift_r2",
        "dit_fid_5min",
    ]
    ranked = sorted(
        (r for r in rows if args.all or r["group"] in {"no DCT", "reference"}),
        key=lambda r: r["patch_fid"],
    )
    for row in ranked[: args.count]:
        print(row["name"], *[round(row[k], 4) if row.get(k) is not None else "—" for k in fields])


if __name__ == "__main__":
    main()
