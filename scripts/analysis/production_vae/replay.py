"""Replay both 30-minute DiTs without retraining or drawing new samples for a decoder."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.vae.model import digest
from stdev.pipelines.vae.selection import write_json
from stdev.training.run_paths import training_run_paths
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
import probe as protocol
from scores import evaluate_photos


def check_scores(
    codec: SteppeRGBAVAE, original: dict, result: dict, fields: tuple[str, ...]
) -> None:
    for name in fields:
        difference = result[name] - original[name]
        result[f"delta_{name}"] = difference
        if codec.preset == "teacher" and abs(difference) > 1e-4:
            raise ValueError(f"Teacher replay differs for {name} by {difference}")


@torch.no_grad()
def opaque_decode(codec: SteppeRGBAVAE, rgb: torch.Tensor) -> torch.Tensor:
    """Raw [N,32,1,16,16] generated codes to [N,128,128,4] uint8 straight RGBA."""
    templates = {}
    rendered = []
    for batch in rgb.split(64):
        if len(batch) not in templates:
            templates[len(batch)] = codec.with_opaque_alpha(batch)[:, 32:].contiguous()
        values = torch.cat((batch, templates[len(batch)]), 1)
        images = codec.decode_raw(values).clamp(0, 1).mul(255).round().byte()
        rendered.append(images.permute(0, 2, 3, 1).cpu())
    return torch.cat(rendered).contiguous()


def compare_teacher(rendered: torch.Tensor, reference: np.ndarray) -> dict:
    """Decoded [N,128,128,4] bytes vs [N,128,128,3] RGB baseline to byte-level error and PSNR."""
    errors = []
    for offset in range(0, len(rendered), 128):
        pixels = rendered[offset : offset + 128, :, :, :3].float()
        baseline = torch.from_numpy(reference[offset : offset + 128].copy())
        errors.append((pixels - baseline).square().mean((1, 2, 3)))
    mse = torch.cat(errors)
    return dict(
        teacher_rgb_psnr=float((-10 * (mse / 255**2).clamp_min(1e-12).log10()).mean()),
        identical_fraction=float((mse == 0).float().mean()),
    )


@torch.no_grad()
def rgb_replay(codec: SteppeRGBAVAE, root: Path, probe: str) -> None:
    results = []
    for seed in (910, 911):
        source = training_run_paths(probe).benchmarks / f"production_{seed}"
        record = json.loads((source / "metrics.json").read_text())
        if record["parent"]["sha256"] != codec.metadata["weights"]["rgb"]["sha256"]:
            raise ValueError("RGB codes for a different parent")
        if record["seed"] != seed or record["smoke"] or record["points"][-1]["minute"] != 30:
            raise ValueError("Expected a complete 30-minute probe")
        path = source / "generated_codes.pt"
        codes = torch.load(path, weights_only=True, map_location="cuda")
        labels = torch.from_numpy(np.load(source / "labels.npy", allow_pickle=False))
        if codes.shape != (3925, 32, 1, 16, 16) or labels.shape != (3925,):
            raise ValueError("Incomplete RGB generation cache")
        rendered = opaque_decode(codec, codes)
        baseline = np.load(source / "samples.npy", mmap_mode="r")
        value = evaluate_photos(
            rendered,
            labels,
            root / f"rgb_{seed}.pt",
            root / f"rgb_{seed}.png",
            f"{codec.preset}   /   RGB {seed}",
        )
        value.update(compare_teacher(rendered, baseline))
        value.update(seed=seed, sha256=digest(path), training_steps=record["points"][-1]["steps"])
        check_scores(codec, record["points"][-1], value, ("fid", "kid", "class_accuracy"))
        results.append(value)
        print("Fixed RGB", seed, "fid", value["fid"], "delta", value["delta_fid"], flush=True)
    write_json(root / "rgb_replay.json", dict(probe=probe, results=results))


@torch.no_grad()
def layer_replay(codec: SteppeRGBAVAE, root: Path, probe: str) -> None:
    results = []
    reference = protocol.evaluation_reference(BENCHMARK_DATA_DIRECTORY / protocol.DATASET)
    extractor = protocol.network("cuda")
    for seed in (910, 911):
        source = training_run_paths(probe).benchmarks / f"production_{seed}"
        record = json.loads((source / "metrics.json").read_text())
        if record["weights"] != [
            codec.metadata["weights"][name]["sha256"] for name in ("rgb", "alpha")
        ]:
            raise ValueError("Layer codes for different encoders")
        point = record["training"]["points"]["timed"]
        if record["seed"] != seed or record["smoke"] or point["seconds"] < 1800:
            raise ValueError("Expected a complete 30-minute layer probe")
        path = source / "timed" / "predictions.pt"
        prediction = torch.load(path, weights_only=True, map_location="cuda")
        codes, labels = prediction["latents"], prediction["labels"]
        if codes.shape != (2368, 48, 16, 16) or labels.shape != (2368,):
            raise ValueError("Incomplete layer generation cache")
        rendered = protocol.decode(codec.model, codes, None)
        features = protocol.extract(rendered, labels, extractor)
        torch.save(features, root / f"layers_{seed}.pt")
        value = protocol.evaluate_layers(reference, features)
        protocol.render_sheet(
            root / f"layers_{seed}.png", rendered, labels, f"{codec.preset}   /   layers {seed}"
        )
        value.update(seed=seed, sha256=digest(path), training_steps=point["steps"])
        check_scores(
            codec, record["results"]["timed"], value, ("fid", "kid", "alpha_fid", "alpha_kid")
        )
        results.append(value)
        print(
            "Fixed layers", seed, "fid", value["fid"], "alpha fid", value["alpha_fid"], flush=True
        )
    write_json(root / "layer_replay.json", dict(probe=probe, results=results))
