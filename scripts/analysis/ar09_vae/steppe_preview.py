"""Show the same full-resolution Axis details at selected Steppe checkpoints with paired CPU noise."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(Path(__file__).parent))
from noise import decode, model_for
from protocol import (
    ARCHITECTURE,
    SUITE,
    Experiment,
    architecture,
    file_digest,
    scales,
    set_residual_scale,
    write_json,
)
from steppe import ANALYSIS, EXPERIMENT, IMAGES, PILOT, read
from texture import REGIONS, SOURCE, header

NAMES = ("flux2", "0132", "0133", "0130")
LABELS = {"flux2": "FLUX.2", "original": "Original", "bicubic": "Bicubic"}
PHOTOS = [
    (350, 289, 140, "Portrait"),
    (841, 374, 32, "Circuit"),
    (292, 336, 433, "Signs"),
    *((i, x - 48, y - 48, label) for i, x, y, label in REGIONS),
]
FOLDER = ANALYSIS / "steppe_preview"
TILE = 256


def get(path: Path) -> torch.Tensor:
    """Load one image as uint8 [1,3,H,W] RGB."""
    with Image.open(path) as file:
        return torch.from_numpy(np.array(file.convert("RGB"))).permute(2, 0, 1).unsqueeze(0)


def bicubic(i: int) -> torch.Tensor:
    """Upsample the exact Axis LR image to uint8 [1,3,1024,1024] RGB with bicubic interpolation."""
    rgb = get(SUITE.dataset_directory / "low_resolution" / f"{i:04d}.png")
    return (
        functional.interpolate(rgb.float(), scale_factor=2, mode="bicubic", align_corners=False)
        .clamp(0, 255)
        .round()
        .byte()
    )


def record(prediction: torch.Tensor, i: int, folder: Path) -> float:
    """Save [1,3,1024,1024] RGB bytes and return their full-frame PSNR."""
    original = get(SOURCE / f"{i:04d}.png")
    assert (
        original.shape == prediction.shape == (1, 3, 1024, 1024) and prediction.dtype == torch.uint8
    )
    error = ((original.double() - prediction) / 255).square().mean()
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"{i:04d}.png"
    Image.fromarray(prediction[0].permute(1, 2, 0).numpy()).save(file)
    assert torch.equal(prediction, get(file))
    return float(-10 * error.log10())


@torch.inference_mode()
def measure(name: str, minute: int, smoke: bool) -> None:
    experiment = Experiment(name, smoke)
    stats = experiment.statistics()
    module, run = architecture()
    set_residual_scale(module, stats)
    module.INFERENCE_DTYPE = torch.float32
    assert module.INFERENCE_SEED == 0 and module.INITIAL_NOISE_SCALE == 1
    checkpoint = experiment.output / (
        "model.safetensors" if minute == 120 or smoke else f"minute_{minute:02d}.safetensors"
    )
    model = module.build_model()
    model.load_state_dict(load_file(checkpoint))
    run.model = model.eval().requires_grad_(False)
    center, spread, _ = scales(stats, "cpu")
    _, low = experiment.maps(evaluation=True)
    vae = model_for(name, "cpu").eval().requires_grad_(False)
    network = vae.model if name == "flux2" else vae
    network.to(memory_format=torch.channels_last)
    indices = [2] if smoke else [row[0] for row in PHOTOS]
    output = (PILOT / "preview" if smoke else FOLDER) / str(minute) / name
    settings = dict(
        name=name,
        indices=indices,
        vae=stats["identity"],
        minute=minute,
        weights=file_digest(checkpoint),
        architecture=file_digest(ARCHITECTURE),
        smoke=smoke,
    )
    tracker = hashlib.sha256()
    observed = []

    def on_first_step(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        """Hash initial sampler noise [B,32,128,128] once at the start of each new pair."""
        if not observed:
            assert torch.all(args[1] == 1) and args[0].dtype == torch.float32
            tracker.update(args[0].numpy())
        observed.append(float(args[1][0]))

    hook = model.register_forward_pre_hook(on_first_step)
    scores = {}
    start = time.monotonic()
    for part in range(0, len(indices), 2):
        rows = indices[part : part + 2]
        source = torch.from_numpy(low[rows])
        observed.clear()
        if smoke:
            source = source[:, :, :16, :16]
        result = run.upscale((source - center) / spread) * spread + center
        assert (
            torch.isfinite(result).all()
            and len(observed) == 30
            and all(a > b for a, b in zip(observed, observed[1:]))
        )
        if smoke:
            assert result.shape == (1, 32, 32, 32)
        for i, codes in zip(rows, result.split(1), strict=True):
            rgb = decode(vae, codes).mul(255).round().byte()
            if smoke:
                assert rgb.shape == (1, 3, 256, 256)
                scores[i] = float(rgb.float().mean())
            else:
                scores[i] = record(rgb, i, output)
            print(
                name, minute, i, round(scores[i], 4), round(time.monotonic() - start, 1), flush=True
            )
    hook.remove()
    write_json(
        output / "example.json",
        dict(**settings, psnr=scores, noise=tracker.hexdigest(), seconds=time.monotonic() - start),
    )


def grid(minute: int) -> None:
    records = [read(FOLDER / str(minute) / name / "example.json") for name in NAMES]
    for name, row in zip(NAMES, records, strict=True):
        assert row["name"] == name and row["minute"] == minute
        assert row["noise"] == records[0]["noise"] and row["indices"] == records[0]["indices"]
        assert row["indices"] == [r[0] for r in PHOTOS]
        assert row["architecture"] == file_digest(ARCHITECTURE) and not row["smoke"]
        out = Experiment(name, False).output
        sha = file_digest(
            out / ("model.safetensors" if minute == 120 else f"minute_{minute:02d}.safetensors")
        )
        assert row["weights"] == sha
        if (out / "train.json").exists() and minute != 120:
            assert any(
                r["minute"] == minute for r in read(out / "train.json")["controls"]["snapshots"]
            )
    paths = {name: FOLDER / str(minute) / name for name in NAMES}
    scores = {
        name: {int(i): s for i, s in record["psnr"].items()}
        for name, record in zip(NAMES, records, strict=True)
    }
    render(minute, PHOTOS, paths, scores, False)


def benchmark() -> None:
    """Verify individual PSNRs for the saved benchmark samples with the same crops as the preview."""
    paths = {name: EXPERIMENT / name / "benchmark" / "images" for name in NAMES}
    scores = {}
    for name, folder in paths.items():
        settings = read(folder.parent / "metrics.json")["settings"]
        assert settings["vae"] == name and settings["minute"] == 120 and not settings["smoke"]
        assert settings["weights"] == file_digest(folder.parents[1] / "model.safetensors")
        assert (
            settings["steps"] == 30
            and settings["shift"] == 2
            and settings["seed"] == 0
            and not settings["hff"]
        )
        data = read(folder.parent / "per_image.json")
        assert data["sample_names"] == [f"{i:04d}" for i in range(1000)]
        scores[name] = dict(enumerate(data["psnr"]))
    photos = [entry for entry in PHOTOS if entry[0] != 292]
    render(120, photos, paths, scores, True)


def render(
    minute: int,
    photos: list[tuple[int, int, int, str]],
    paths: dict[str, Path],
    scores: dict[str, dict[int, float]],
    full: bool,
) -> None:
    """Show byte-exact saved pixels and compute full-frame PSNR for each of the selected photographs."""
    columns = ["original", "bicubic", *NAMES]
    pitch = TILE + 12
    first = 132
    width = first + pitch * len(columns)
    height = 154 + (TILE + 45) * len(photos) + 37
    image = Image.new("RGB", (width, height), "#112539")
    draw = ImageDraw.Draw(image)
    header(draw, 20, 37, f"Steppe 2× after {minute} minutes of training", 29, True)
    header(
        draw,
        20,
        82,
        "Axis v1   /   512 → 1024   /   Native 256 px details   /   GPU benchmark   /   30 Euler steps   /   Shift 2   /   Seed 0   /   Captions give full-image PSNR"
        if full
        else "Axis v1   /   512 → 1024   /   Native 256 px details   /   CPU float32 sampling and decoding   /   30 Euler steps   /   One seed   /   Captions give full-image PSNR",
        18,
    )
    for j, key in enumerate(columns):
        header(draw, first + j * pitch + TILE // 2, 125, LABELS.get(key, key), 20, True, "mm")
    from steppe_steps import estimate
    from steppe_steps import measure as color_steps

    regions = []
    counts = {key: [] for key in columns}
    quality = {key: [] for key in columns if key != "original"}
    for p, (i, x, y, label) in enumerate(photos):
        top = 154 + (TILE + 45) * p
        header(draw, 16, top + 119, label, 17, True)
        header(draw, 16, top + 145, f"{i:04d}", 16)
        original = get(SOURCE / f"{i:04d}.png")
        for j, key in enumerate(columns):
            if key == "original":
                raw = original
            elif key == "bicubic":
                raw = bicubic(i)
            else:
                raw = get(paths[key] / f"{i:04d}.png")
            counts[key].append(color_steps(raw.float() / 255, original.float() / 255))
            region = raw[0, :, y : y + TILE, x : x + TILE].permute(1, 2, 0).numpy()
            left = first + j * pitch
            regions.append((left, top, region))
            image.paste(Image.fromarray(region), (left, top))
            if key != "original":
                psnr = float(-10 * (((original.double() - raw) / 255).square().mean()).log10())
                quality[key].append(psnr)
                if key in NAMES:
                    assert abs(scores[key][i] - psnr) < 1e-5
                header(draw, left + TILE // 2, top + TILE + 18, f"{psnr:.2f} dB", 18, False, "mm")
    header(
        draw,
        20,
        height - 20,
        "All crops are drawn from the 1,000-photo GPU benchmark. Each Steppe model was trained for two hours on 20,000 pairs with the indicated VAE."
        if full
        else "Selected photographs for visual comparison. The separate 1,000-photo GPU benchmark uses its own random number stream and inference precision.",
        16,
    )
    IMAGES.mkdir(exist_ok=True, parents=True)
    path = IMAGES / (f"details-{minute}-gpu.png" if full else f"preview-{minute}-cpu.png")
    image.save(path)
    with Image.open(path) as sheet:
        for x, y, a in regions:
            assert np.array_equal(a, np.asarray(sheet.crop((x, y, x + TILE, y + TILE))))
    print(path, len(regions), "tiles verified")
    data = {}
    for key in columns:
        steps = torch.cat(counts[key])
        source = estimate(steps[:, 2])[0]
        own = estimate(steps[:, 1])[0]
        scores_key = quality.get(key, [])
        data[key] = dict(psnr=scores_key, source_mask=source, prediction=own)
        print(
            key,
            "dB",
            round(float(np.mean(scores_key)), 4) if scores_key else None,
            "excess points own / source",
            round(own["excess"], 4),
            round(source["excess"], 4),
        )
    write_json(FOLDER / f"{path.stem}.json", dict(photos=photos, scores=data))


def source_control(smoke: bool) -> None:
    """Compare direct bicubic interpolation of the uncoded RGB input with native 1024² Axis targets."""
    from frequency import ratios, statistics
    from steppe_steps import estimate
    from steppe_steps import measure as color_steps

    metadata = read(SUITE.dataset_directory / "manifest.json")["sample_names"]
    assert metadata == [f"{i:04d}" for i in range(1000)]
    raw = np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="c")
    assert raw.shape == (1000, 1024, 1024, 3) and raw.dtype == np.uint8
    pilot = read(FOLDER / "preview-30-cpu.json")
    original_scores = {
        entry[0]: s
        for entry, s in zip(pilot["photos"], pilot["scores"]["bicubic"]["psnr"], strict=True)
    }
    indices = sorted(original_scores) if smoke else list(range(1000))
    moments = []
    scores = []
    measurements = []
    for first in range(0, len(indices), 4):
        rows = indices[first : first + 4]
        original = torch.from_numpy(raw[rows]).permute(0, 3, 1, 2)
        prediction = torch.cat([bicubic(i) for i in rows])
        errors = ((prediction.double() - original) / 255).square().mean((1, 2, 3))
        psnr = -10 * errors.log10()
        for i, value in zip(rows, psnr, strict=True):
            if i in original_scores:
                assert abs(float(value) - original_scores[i]) < 1e-5
        scores.extend(psnr.tolist())
        moments.append(statistics(prediction.float() / 255, original.float() / 255))
        measurements.append(color_steps(prediction.float() / 255, original.float() / 255))
    counts = torch.cat(measurements)
    values = torch.cat(moments)
    summary = ratios(values.sum(0).numpy())
    report = {
        label: estimate(counts[:, i])[0]
        for i, label in enumerate(("original", "prediction", "source_mask"))
    }
    if smoke:
        for i in ("prediction", "source_mask"):
            assert abs(report[i]["excess"] - pilot["scores"]["bicubic"][i]["excess"]) < 1e-7
    else:
        write_json(
            FOLDER / "direct-bicubic.json",
            dict(
                indices=indices,
                psnr=scores,
                steps=report,
                counts=counts.tolist(),
                frequency=values.tolist(),
                ratios=summary.tolist(),
            ),
        )
    print("Bicubic from uncoded RGB", len(indices), "dB", np.mean(scores))
    print("Power and correlation", summary[:4, [0, 4]])
    print("8 px excess", {k: round(r["excess"], 5) for k, r in report.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("minute", type=int, choices=(30, 60, 90, 120))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--bicubic", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    if args.bicubic:
        assert not args.names and not args.benchmark
        source_control(args.smoke)
    elif args.benchmark:
        assert args.minute == 120 and not args.smoke and not args.names
        benchmark()
    elif args.report_only:
        grid(args.minute)
    else:
        assert args.names
        for name in args.names:
            measure(name, args.minute, args.smoke)


if __name__ == "__main__":
    main()
