"""Cross each tuned Steppe condition with the original and local WiT decoders."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from stdev.benchmark.image_quality import (
    QUALITY_BATCH_SIZE,
    ImageBenchmarkSet,
    build_fid_evaluator,
    evaluate_quality,
)

sys.path.insert(0, str(Path(__file__).parent))
from response_axis import (
    EXPERIMENT,
    SUITE,
    FeatureRecorder,
    architecture,
    checkpoint,
    get_vae,
    scales,
    score,
    set_residual_scale,
)
from response_controls import BASE, ROOT, SCRATCH, TRIALS, digest, read, weights, write_json
from response_summary import FEATURES, omitted

DECODERS = (BASE, *TRIALS)
COUNT = 1000
BATCH = QUALITY_BATCH_SIZE


def checkpoint_identity() -> dict:
    _, original = checkpoint(EXPERIMENT)
    settings = read(DATA / "metrics.json")["settings"]
    assert settings["weights"] == original["weights"] and settings["conditioning_encoder"] == SOURCE
    assert settings["verification"]["weights"] == digest(weights(SOURCE))
    assert settings["controls"] == original["controls"] and settings["steps"] == 30
    return settings


def part(index: int) -> Path:
    return TEMP / f"{index:04d}.pt"


@torch.no_grad()
def replay(rank: int, ranks: int, smoke: bool) -> None:
    start = time.monotonic()
    cv2.setNumThreads(1)
    checkpoint_identity()
    model = get_vae(SOURCE).eval().requires_grad_(False)
    path, _ = checkpoint(EXPERIMENT)
    stats = EXPERIMENT.statistics()
    center, spread, _ = scales(stats, "cuda")
    module, run = architecture()
    set_residual_scale(module, stats)
    network = module.build_model()
    network.load_state_dict(load_file(path))
    run.model = network.to("cuda", module.INFERENCE_DTYPE).eval().requires_grad_(False)
    dataset = ImageBenchmarkSet(SUITE.dataset_directory, (), COUNT)
    high = torch.from_numpy(EXPERIMENT.maps(True)[0])
    known = torch.load(DATA / "predictions.pt", map_location="cpu", weights_only=True, mmap=True)
    records = read(DATA / "per_image.json")
    assert list(dataset.sample_names) == records["sample_names"]
    assert BATCH == 8 and 0 <= rank < ranks
    TEMP.mkdir(exist_ok=True, parents=True)
    verified = 0
    batches = [0] if smoke else range(rank, COUNT // BATCH, ranks)
    for i in batches:
        ids = torch.arange(i * BATCH, (i + 1) * BATCH)
        names = [dataset.sample_names[j] for j in ids.tolist()]
        images = dataset.load_pixels(dataset.low_resolution_directory, names)
        source = model.encode(images)[:, :, 0].float().contiguous()
        values = run.upscale((source - center) / spread) * spread + center
        error = values - high[ids].cuda()
        for key, difference in (
            ("latent_mse_hr", error),
            ("standardized_latent_mse_hr", error / spread),
        ):
            expected = np.array(records[key])[ids.numpy()]
            np.testing.assert_array_equal(
                expected, difference.square().mean((1, 2, 3)).cpu().numpy()
            )
        raw = values.cpu()
        for offset, index in enumerate(ids.tolist()):
            if index in known["indices"]:
                assert torch.equal(raw[offset], known["predicted"][known["indices"].index(index)])
                verified += 1
        if not smoke:
            path = part(i)
            torch.save(raw, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    print(
        "Replayed",
        rank,
        len(batches),
        "batches",
        verified,
        "stored predictions identical",
        time.monotonic() - start,
        flush=True,
    )


def seal() -> None:
    metadata = checkpoint_identity()
    known = torch.load(DATA / "predictions.pt", map_location="cpu", weights_only=True, mmap=True)
    high = torch.from_numpy(EXPERIMENT.maps(True)[0])
    expected = read(DATA / "per_image.json")
    all_files = []
    for i in range(COUNT // BATCH):
        raw = torch.load(part(i), map_location="cpu", weights_only=True)
        assert raw.shape == (BATCH, 32, 128, 128) and torch.isfinite(raw).all()
        region = slice(i * BATCH, (i + 1) * BATCH)
        errors = (raw - high[region]).square().mean((1, 2, 3)).numpy()
        np.testing.assert_allclose(errors, expected["latent_mse_hr"][region], rtol=2e-6, atol=1e-7)
        for offset in range(BATCH):
            index = region.start + offset
            if index in known["indices"]:
                assert torch.equal(raw[offset], known["predicted"][known["indices"].index(index)])
        all_files.append(digest(part(i)))
    write_json(
        TARGET / "manifest.json",
        dict(files=all_files, settings=metadata, exact=len(known["indices"])),
    )
    print("Verified", len(all_files), "batches and", len(known["indices"]), "stored tensors")


@torch.no_grad()
def decode(name: str, smoke: bool) -> None:
    started = time.monotonic()
    cv2.setNumThreads(1)
    info = read(TARGET / "manifest.json")
    assert info["settings"] == checkpoint_identity()
    dataset = ImageBenchmarkSet(SUITE.dataset_directory, (), COUNT)
    model = get_vae(name).eval().requires_grad_(False)
    out = TARGET / name
    seen = []

    def render(ids: torch.Tensor) -> torch.Tensor:
        """Get raw [B,3,1024,1024] RGB floats on the unit scale for B=8 contiguous Axis indices."""
        i = ids[0].item() // BATCH
        assert torch.equal(ids.cpu(), torch.arange(i * BATCH, (i + 1) * BATCH))
        assert digest(part(i)) == info["files"][i]
        raw = torch.load(part(i), map_location="cpu", weights_only=True).cuda()
        seen.append(i)
        return torch.cat([model.decode(z.unsqueeze(2)).float() for z in raw.split(4)])

    if smoke:
        pixels = render(torch.arange(BATCH))
        assert pixels.shape == (BATCH, 3, 1024, 1024) and torch.isfinite(pixels).all()
        if name == SOURCE:
            target = dataset.load_pixels(
                dataset.ground_truth_directory, dataset.sample_names[:BATCH]
            )
            prediction = pixels.clamp(0, 1).mul(255).round().div(255)
            psnr = -10 * (prediction.double() - target.double()).square().mean((1, 2, 3)).log10()
            np.testing.assert_allclose(
                psnr.cpu(), read(DATA / "per_image.json")["psnr"][:BATCH], rtol=0, atol=1e-6
            )
        print(name, "verified")
        return
    assert name in DECODERS and name != SOURCE
    evaluator = build_fid_evaluator(dataset, SUITE.statistics_directory, 1024)
    observer = FeatureRecorder(evaluator)
    quality = evaluate_quality(render, dataset, evaluator, 1024, out / "images", 32)
    assert seen == list(range(COUNT // BATCH))
    observer.finish(COUNT, out / "patch_features.npy")
    settings = dict(
        info["settings"],
        decoder=name,
        decoder_weights=digest(weights(name)),
        manifest=digest(TARGET / "manifest.json"),
    )
    settings["name"] = f"ar09_steppe_{BASE}_encoder_{SOURCE}_decoder_{name}"
    write_json(
        out / "metrics.json",
        dict(settings=settings, quality=quality, seconds=time.monotonic() - started),
    )
    print(name, quality, round(time.monotonic() - started, 1), flush=True)


def scores(name: str) -> None:
    original = read(FEATURES / ("0133_120.json" if name == BASE else f"{BASE}_{name}_120.json"))
    paired = read(FEATURES / f"{BASE}_{SOURCE}_lr_120.json")
    candidate = score(f"{BASE}_{SOURCE}_lr_{name}", 120, TARGET / name)
    row = read(TARGET / name / "metrics.json")
    assert row["settings"]["manifest"] == digest(TARGET / "manifest.json")
    result = dict(
        quality=row["quality"],
        versus_fixed=omitted(original, candidate),
        versus_pair=omitted(paired, candidate),
    )
    write_json(TARGET / name / "comparisons.json", result)
    print(name, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["replay", "seal", "render", "scores"])
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--source", choices=TRIALS[1:], default=TRIALS[-1])
    parser.add_argument("--name", choices=DECODERS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    SOURCE = args.source
    DATA = ROOT / "conditioned" / SOURCE
    TEMP = SCRATCH / "alternate_condition" / SOURCE
    TARGET = ROOT / "alternate_condition" / SOURCE
    if args.task == "replay":
        replay(args.rank, args.ranks, args.smoke)
    elif args.task == "seal":
        seal()
    elif args.task == "render":
        decode(args.name or SOURCE, args.smoke)
    else:
        assert args.name is not None and args.name != SOURCE
        scores(args.name)
