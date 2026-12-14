"""Evaluate the width-384 WiTs on Axis and Imagenette at matched optimization steps."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator

sys.path.insert(0, str(Path(__file__).parent))
from distill_curve import load
from distill_eval import DIT, EXPERIMENT, ROOT, SUITE, Evaluator, codes, decode, verify
from distill_summary import generation, steppe
from frozen_curve import payload
from patch_effect import DESTINATION, FeatureRecorder
from response_controls import digest, directory, read, write_json

DEPTHS = {"0171": 2, "0157": 4, "0169": 6}
DEST = ROOT / "depth"
UPDATES = (2048, 4096, 11512)


def stages(name: str) -> dict[str, dict]:
    """Recover times and schedules for identical examples, plus the 30-minute endpoint."""
    record = read(directory(name) / "train.json")
    parent = read(directory("0157") / "train.json")
    for field in (
        "seed",
        "first_batch",
        "initial_encoder",
        "parent_weights",
        "lr",
        "gram",
        "pairs",
        "feature",
        "generated",
        "detail",
    ):
        assert record[field] == parent[field], field
    assert not record["synchronized"] and record["samples"] == record["steps"] * 16
    stages = {"model": dict(seconds=record["seconds"], steps=record["steps"])}
    for count in UPDATES:
        if name == "0157" and count == 11512:
            key = "half"
            row = dict(**record["snapshots"][0], constant_lr=True)
        else:
            key = f"update_{count}"
            row = read(directory(name) / "checkpoints" / (key + ".json"))
        assert row["steps"] == count and (count == 11512 or row["constant_lr"])
        if row["constant_lr"]:
            assert row["seconds"] <= 990.0
            row.setdefault("lr", record["lr"])
            assert np.isclose(row["lr"], record["lr"])
        stages[key] = row
    for stage, data in stages.items():
        data["checkpoint"] = digest(directory(name) / "checkpoints" / (stage + ".pt"))
    return stages


def check(name: str) -> dict:
    """Confirm the fixed encoder and inspect common decoder widths at every snapshot."""
    evidence = verify(name)
    records = stages(name)
    assert records["model"]["checkpoint"] == evidence["weights"]
    for key in records:
        decoder = load(name, key).decoder
        assert decoder[0].out_channels == 384 and decoder[2].out_channels == 4 * 192
        assert decoder[5].out_channels == 4 * 96 and decoder[8].out_channels == 12
        assert len(decoder[1]) == DEPTHS[name] and decoder.condition.out_channels == 2 * (192 + 96)
    return records


def axis(
    model: torch.nn.Module,
    latents: torch.Tensor,
    truth: torch.Tensor,
    batch: int,
    smoke: bool,
    feature_path: Path | None = None,
) -> dict:
    """Score raw FP32 [N,32,128,128] codes against [1000,1024,1024,3] RGB bytes."""
    dataset = ImageBenchmarkSet(SUITE.dataset_directory, (), 1000)
    assert dataset.sample_names == [f"{i:04d}" for i in range(1000)]
    evaluator = build_fid_evaluator(dataset, SUITE.statistics_directory, 1024)
    recorder = FeatureRecorder(evaluator) if feature_path else None
    psnr = []
    assert latents.shape[1:] == (32, 128, 128) and latents.dtype == torch.float32
    assert len(latents) == 1000 or (smoke and len(latents) == batch)
    assert truth.shape == (1000, 1024, 1024, 3) and truth.dtype == torch.uint8
    for start in range(0, batch if smoke else 1000, batch):
        section = slice(start, start + batch)
        draws = latents[section].cuda()
        rgb = torch.cat([model.decode(chunk.unsqueeze(2)).float() for chunk in draws.split(4)])
        clipped = rgb.clamp(0, 1).mul(255).round().div(255)
        evaluator.update(clipped)
        target = truth[section].cuda().permute(0, 3, 1, 2).float() / 255
        errors = (target.double() - clipped.double()).square().mean((1, 2, 3)).clamp_min(1e-12)
        psnr.extend((-10 * errors.log10()).tolist())
    assert np.isfinite(psnr).all()
    if feature_path and recorder:
        assert not smoke and len(latents) == 1000
        recorder.finish(len(latents), feature_path)
    return dict(psnr=float(np.mean(psnr)), **({} if smoke else evaluator.compute()))


def imagenette(model: torch.nn.Module, samples: dict, smoke: bool) -> dict:
    """Compute FID on the exact same 3,925 small DiT outputs used for every decoder."""
    evaluator = Evaluator()
    for chunk in samples["codes"].split(64):
        pixels = decode(model, chunk.cuda())
        evaluator.update(pixels)
        if smoke:
            assert torch.isfinite(pixels).all() and pixels.size() == (64, 3, 128, 128)
            return {}
    return evaluator.compute(samples["labels"].cuda())


def verify_endpoint(name: str, scores: dict) -> None:
    """Require the final cached-code replay to reproduce the three full benchmark runs."""
    saved = dict(
        photo=read(directory(name) / "benchmark" / "metrics.json")["quality"],
        steppe=read(steppe(name) / "metrics.json")["quality"],
        dit=read(generation(name) / "metrics.json"),
    )
    for source, keys in (
        ("photo", ("patch_fid", "fid", "psnr")),
        ("steppe", ("patch_fid", "fid", "psnr")),
        ("dit", ("fid", "kid", "class_accuracy")),
    ):
        for key in keys:
            np.testing.assert_allclose(
                scores[source][key],
                saved[source][key],
                rtol=0,
                atol=1e-5,
                err_msg=f"{name} {source} {key}",
            )


@torch.no_grad()
def measure(name: str, smoke: bool) -> None:
    records = check(name)
    high = None
    photo_hash = None
    predicted = codes(EXPERIMENT)
    truth = torch.from_numpy(np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="c"))
    samples = torch.load(DIT, weights_only=True, map_location="cpu", mmap=True)
    reference = read(generation(name) / "metrics.json")
    assert payload(samples["codes"]) == reference["codes"]
    assert samples["settings"]["dit"] == reference["dit"]
    for stage, info in records.items():
        started = time.monotonic()
        model = load(name, stage).to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        if stage == "model":
            count = 4 if smoke else len(truth)
            means = []
            for pixels in truth[:count].split(4):
                data = pixels.cuda().permute(0, 3, 1, 2).float() / 255
                means.append(model.encode(data)[:, :, 0].float().cpu())
            high = torch.cat(means).contiguous(memory_format=torch.channels_last)
            photo_hash = payload(high)
            del means
        assert high is not None and photo_hash is not None
        scores = dict(
            photo=axis(
                model,
                high,
                truth,
                4,
                smoke,
                DESTINATION / (name + ".npy") if stage == "model" and not smoke else None,
            ),
            steppe=axis(model, predicted, truth, 8, smoke),
            dit=imagenette(model, samples, smoke),
        )
        if not smoke:
            if stage == "model":
                verify_endpoint(name, scores)
            item = dict(
                name=name,
                blocks=DEPTHS[name],
                width=384,
                stage=stage,
                photo_codes=photo_hash,
                **info,
                **scores,
            )
            write_json(DEST / f"{name}_{stage}.json", item)
        print(
            name,
            stage,
            info["steps"],
            *(row.get("patch_fid", row.get("fid", row.get("psnr"))) for row in scores.values()),
            round(time.monotonic() - started, 1),
            flush=True,
        )
        if smoke:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=DEPTHS)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(args.name, check(args.name))
    else:
        DEST.mkdir(exist_ok=True, parents=True)
        measure(args.name, args.smoke)


if __name__ == "__main__":
    main()
