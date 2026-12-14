"""Print the seven measured AR10 rounds with checkpoint and layer-probe provenance checks."""

import csv
import sys
from pathlib import Path

from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    MODELS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    research_run_directory,
)

sys.path.insert(0, str(Path(__file__).parent))
from compare import folder
from summary import ANALYSIS, EXPERIMENTS, describe, read
from width import digest

ROUNDS = (
    ("0000", "0001", "0002", "0003"),
    ("0004", "0005", "0006", "0007"),
    ("0008", "0009", "0010", "0011"),
    ("0012", "0013", "0015", "0016"),
    ("0029", "0030", "0031", "0032"),
    ("0037", "0038", "0039", "0040"),
    ("0041", "0042", "0043", "0044"),
)
PROBES = EXPERIMENTS / "learnability" / "layers" / "910"


def layer_scores(name: str, weights: str, reference: dict) -> dict:
    """Check the inputs and random draws before reporting equal-update and fixed-time EMA scores."""
    trial = read(PROBES / name / "metrics.json")
    assert trial["vae"] == name and trial["weights"] == weights and trial["task"] == "layers"
    assert trial["seed"] == 910 and trial["hff"] is None and not trial["smoke"]
    assert trial["posterior"] == "mean" and trial["dtype"] == "bf16"
    for key in ("train_sha256", "test_sha256", "train", "test"):
        assert trial["data"][key] == reference["data"][key], (name, key)
    schedule = trial["training"]["points"]
    assert trial["training"]["trunk"] == reference["training"]["trunk"]
    assert schedule["matched"]["draw"] == reference["training"]["points"]["matched"]["draw"]
    assert schedule["matched"]["steps"] == 15136 and schedule["timed"]["seconds"] >= 300
    for point in ("matched", "timed"):
        result = trial["results"][point]
        assert result["steps"] == 24 and result["sampling_seed"] == 810
        assert result["samples"] == 2368 and result["color_samples"] == 2048
    fixed = trial["results"]["matched"]
    timed = trial["results"]["timed"]
    return dict(
        layer_fid_15136=fixed["fid"],
        mask_fid_15136=fixed["alpha_fid"],
        layer_kid_15136=fixed["kid"],
        mask_kid_15136=fixed["alpha_kid"],
        updates_300s=schedule["timed"]["steps"],
        layer_fid_300s=timed["fid"],
        mask_fid_300s=timed["alpha_fid"],
    )


def results() -> list[dict]:
    """Build the archive only from measured trials, including the zero-update control and references."""
    reference = read(PROBES / "ming" / "metrics.json")
    assert reference["data"]["train"] == 37888 and reference["data"]["test"] == 2368
    photos = read(EXPERIMENTS / "learnability" / "photo" / "910" / "full" / "metrics.json")
    for section, root in (("train", TRAINING_DATA_DIRECTORY), ("test", BENCHMARK_DATA_DIRECTORY)):
        assert (
            digest(root / "ar09_imagenette_128" / "manifest.json")
            == photos["data"][section + "_sha256"]
        )
        assert (
            digest(root / "rgba_generation_v1" / "manifest.json")
            == reference["data"][section + "_sha256"]
        )
    alpha_digest = read(BENCHMARK_DATA_DIRECTORY / "rgba_layers_v1" / "manifest.json")["sha256"]
    rgb = digest(research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt")
    ming = digest(
        MODELS_DIRECTORY / "Ming-Image-0.2-Design" / "vae" / "diffusion_pytorch_model.safetensors"
    )
    assert photos["task"] == "photo" and photos["vae"] == "full" and photos["weights"] == rgb
    assert photos["seed"] == 910 and photos["hff"] is None and not photos["smoke"]
    assert photos["posterior"] == "mean" and photos["dtype"] == "bf16"
    assert photos["data"]["channels"] == 32 and photos["data"]["train"] == 37876
    assert photos["training"]["points"]["matched"]["steps"] == 15136
    photo_result = photos["results"]["matched"]
    assert photo_result["samples"] == photos["data"]["test"] == 3925
    assert photo_result["steps"] == 24 and photo_result["sampling_seed"] == 810
    phases = {"0133": "reference", "oracle": "reference", "ming": "reference", "0028": "control"}
    phases.update({name: str(i) for i, group in enumerate(ROUNDS, 1) for name in group})
    rows = []
    for name, phase in phases.items():
        record, _ = describe(name)
        benchmark = read(folder(name) / "metrics.json")
        settings = benchmark["settings"]
        assert benchmark["rgba"]["foreground_color"] == 1024 and benchmark["rgba"]["views"] == 2
        matched_digest = None
        assert settings["axis"] == 1000 and settings["sampler"] == "posterior mean"
        assert settings["transparent"] == alpha_digest
        if name in ("0133", "oracle"):
            weights = rgb
            layout = "RGB only" if name == "0133" else "supplied alpha"
        elif name == "ming":
            weights = ming
            layout = "shared"
        else:
            weights = digest(folder(name).parent / "checkpoints" / "model.pt")
            assert weights == settings["weights"], name
            layout = "shared"
            if record["config_SPLIT"]:
                independent = (
                    record["config_ENCODER_FLOW"] == record["config_DECODER_FLOW"] == "none"
                )
                layout = "independent" if independent else "coupled"
            if phase.isdigit():
                assert record["config_SECONDS"] == 1800 and record["seconds"] >= 1800
                paired = read(ANALYSIS / "at_updates" / (name + ".json"))
                assert paired["name"] == name and paired["checkpoint"] == "matched.pt"
                assert (
                    paired["training"]
                    == record["snapshot_steps"]
                    == record["config_PAIRED_STEPS"]
                    == 8192
                )
                assert paired["samples"] == 8192 and paired["reference"] == alpha_digest
                matched_digest = digest(folder(name).parent / "checkpoints" / "matched.pt")
                assert paired["weights"] == matched_digest, name
                assert paired["fid"] == record["matched_full_composite_fid"]
            else:
                assert record["steps"] == 0
        row = dict(
            round=phase,
            run=name,
            layout=layout,
            channels=record["channels"],
            parameters=record["parameters"],
            vae_updates=record.get("steps"),
            axis_patch_fid=record["axis_patch_fid"],
            axis_psnr=record["axis_psnr"],
            encode_ms=record["encode_ms"],
            decode_ms=record["decode_ms"],
            matched_sha256=matched_digest,
            weights_sha256=weights,
        )
        if name == "0133":
            row["rgb_only_fid_15136"] = photo_result["fid"]
        else:
            row.update(
                composite_fid_8192=record.get("matched_full_composite_fid"),
                composite_fid=record["composite_fid"],
                composite_lpips=record["native_composite_lpips"],
                alpha_mae=record["native_alpha_mae"],
                edge_mae=record["native_edge_mae"],
                thin_text_dice=record["strokes_text_128_all_thin_dice"],
                aim_transparent_mae=record["aim_transparent_alpha_mae"],
            )
            if name != "oracle":
                row["noise_10_alpha_change"] = record["response_noise_10_native_alpha_change"]
                row.update(layer_scores(name, weights, reference))
        rows.append(row)
    return rows


def main() -> None:
    rows = results()
    fields = list(dict.fromkeys(key for row in rows for key in row if not key.endswith("_sha256")))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=fields + ["matched_sha256", "weights_sha256"], lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.8f}" if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
