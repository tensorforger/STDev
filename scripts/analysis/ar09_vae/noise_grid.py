"""One real CPU float32 encode per model and matched clean/noisy decoder comparisons."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, REPOSITORY_ROOT

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise"
CALIBRATION = ROOT / "4klsdb_256_32_12_cpu_quick"
LABELS = {
    "flux2": "FLUX.2 full",
    "qwen": "Qwen-Image 2.1",
    "0003": "0003 · Learned",
    "0018": "0018 · DCT",
    "0022": "0022 · DCT + dual path",
}
DEFAULT_MODELS = tuple(LABELS)
LABELS.update(
    {
        "kvae": "KVAE-2D-3.0",
        "flux2_small": "FLUX.2 small decoder",
        "0019": "0019 · Lapped DCT",
        "0028": "0028 · Learned DC",
        "0029": "0029 · Blended DCT",
        "0030": "0030 · Learned",
        "0031": "0031 · Learned + DINO",
    }
)


@torch.inference_mode()
def generate(name: str, source: Path, folder: Path, levels: list[int]) -> None:
    """Save 1024² decodes with nested noise levels from the same standard Gaussian draw."""
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
    from noise import decode, encode, load_images, model_for

    assert not torch.cuda.is_available()
    model = model_for(name, "cpu")
    assert all(p.device.type == "cpu" for p in model.parameters())
    image = (
        torch.from_numpy(np.array(Image.open(source).convert("RGB"))).permute(2, 0, 1).float()[None]
        / 255
    )
    z = encode(model, image)
    path = CALIBRATION / name / "metrics.json"
    if path.exists():
        calibration = json.loads(path.read_text())
        assert calibration["settings"]["device"] == "cpu"
        deviation = torch.tensor(calibration["deviation"]).reshape(1, -1, 1, 1)
    else:
        samples = load_images("4klsdb", 32, 256)
        calibration_latents = torch.cat([encode(model, x) for x in samples.split(2)])
        deviation = calibration_latents.std((0, 2, 3), keepdim=True)
    generator = torch.Generator().manual_seed(9)
    white = torch.randn(z.shape, generator=generator)
    assert z.dtype == torch.float32 and z.device.type == "cpu" and z.shape[1] == deviation.shape[1]
    stats = {
        "model": name,
        "image": source.name,
        "device": "cpu",
        "dtype": "float32",
        "seed": 9,
        "deviation": deviation.flatten().tolist(),
        "levels": levels,
        "latents": list(z.shape),
    }
    for mode, scale in [("mean", deviation.mean()), ("channel", deviation)]:
        for level in levels:
            if level == 0 and mode == "channel":
                continue
            result = decode(model, z + white * scale * (level / 100))
            assert (
                result.shape == image.shape
                and result.isfinite().all()
                and result.device.type == "cpu"
            )
            if level == 0:
                clean = result
            reference = clean if level else image
            score = -10 * torch.log10((result - reference).square().mean())
            key = f"{name}_{mode}_{level}"
            stats[key] = float(score)
            array = result[0].permute(1, 2, 0).mul(255).round().byte().numpy()
            Image.fromarray(array).save(folder / f"{key}.png", compress_level=2)
            print(key, score.item(), flush=True)
            (folder / f"{name}.json").write_text(json.dumps(stats, indent=2))


def compose(
    source: Path,
    folder: Path,
    mode: str,
    detail: bool,
    rows: list[str],
    levels: list[int],
    errors: bool = False,
) -> None:
    """Place lossless 1:1 image tiles with labels on their own rows."""
    size = 320 if detail else 1024
    unit = size / 320
    padding = round(13 * unit)
    gap = round(4 * unit)
    top = round(105 * unit)
    header = round(33 * unit)
    height = top + (size + header) * len(rows) + round(41 * unit)
    width = 4 * size + 3 * gap + 2 * padding
    canvas = Image.new("RGB", (width, height), "#101922")
    pen = ImageDraw.Draw(canvas)

    def label(
        x: float,
        y: float,
        text: str,
        points: int,
        color: str = "#f2f6fa",
        bold: bool = False,
        anchor: str = "lm",
    ) -> None:
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        pen.text(
            (x, y),
            text,
            fill=color,
            font=ImageFont.truetype(face, round(points * unit)),
            anchor=anchor,
        )

    scale_title = "One shared noise scale" if mode == "mean" else "Per-channel noise scales"
    suffix = "320 px detail" if detail else "1024 px full image"
    title = "Where does the noise appear?" if errors else f"Latent noise   /   {scale_title}"
    label(padding, 26 * unit, title, 24, bold=True)
    label(
        width - padding,
        26 * unit,
        f"Axis {source.stem}    ·    {suffix}    ·    CPU float32",
        15,
        "#a4ceda",
        anchor="rm",
    )
    explanation = (
        "Mean of channel standard deviations"
        if mode == "mean"
        else "Each channel’s own standard deviation"
    )
    subtitle = f"{explanation}    ·    32 calibration crops    ·    Identical Gaussian draw across strengths"
    if errors:
        subtitle = "Noise uses each latent channel’s own standard deviation. Gray shows no change. Error colors are amplified 8×."
    label(
        padding,
        55 * unit,
        subtitle,
        15,
        "#c0d0dc",
    )
    for col, level in enumerate(levels):
        left = padding + col * (size + gap)
        heading = "0%   ·   clean decode" if not level else f"{level}% noise"
        if errors:
            heading = "Clean decode" if not level else f"{level}% noise  ·  error ×8"
        label(
            left + size / 2,
            88 * unit,
            heading,
            18,
            "#86e1ce",
            True,
            "mm",
        )
    for row, name in enumerate(rows):
        title = LABELS.get(name, name)
        y = top + row * (size + header)
        values = json.loads((folder / f"{name}.json").read_text())
        label(padding, y + header / 2, title, 15, bold=True)
        for col, level in enumerate(levels):
            left = padding + col * (size + gap)
            key = f"{name}_{mode if level else 'mean'}_{level}"
            if level:
                label(
                    left + size / 2,
                    y + header / 2,
                    f"{values[key]:.2f} dB",
                    14,
                    "#d4dfeb",
                    anchor="mm",
                )
            with Image.open(folder / f"{key}.png") as image:
                assert image.size == (1024, 1024)
                tile = image.crop((222, 65, 542, 385)) if detail else image
                if errors:
                    pixels = np.array(tile, dtype=np.int16)
                    if level == 0:
                        clean = pixels
                    else:
                        difference = np.clip(128 + 8 * (pixels - clean), 0, 255).astype(np.uint8)
                        tile = Image.fromarray(difference)
                canvas.paste(tile, (left, y + header))
    caption = "PSNR compares each noisy result with its own clean decode. Higher is more robust. All images use the posterior mean."
    if errors:
        caption = "Differences are measured on 8-bit PNGs. PSNR is measured before rounding, over the whole image, against each clean decode."
    label(
        padding,
        height - 19 * unit,
        caption,
        14,
        "#c0d0dc",
    )
    destination = folder / f"axis-{source.stem}-{mode}-{'detail' if detail else 'full'}.png"
    if errors:
        destination = folder / f"axis-{source.stem}-errors-8x.png"
    canvas.save(destination, compress_level=4)
    print(destination, canvas.size, flush=True)


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--rows", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--levels", nargs=4, type=int, default=[0, 10, 20, 50])
    parser.add_argument("--tag", default="")
    parser.add_argument("--detail-only", action="store_true")
    parser.add_argument(
        "--errors",
        action="store_true",
        help="Include a detail grid of per-channel noise errors amplified eightfold",
    )
    parser.add_argument("--index", type=int, default=350)
    args = parser.parse_args()
    source = (
        BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_flux2_2x" / "ground_truth" / f"{args.index:04d}.png"
    )
    folder = ROOT / f"axis_{args.index:04d}_cpu"
    assert all(
        name in LABELS or (name.isdigit() and len(name) == 4)
        for name in [*args.rows, *([args.model] if args.model else [])]
    )
    assert args.levels[0] == 0 and sorted(set(args.levels)) == args.levels
    if args.tag:
        assert args.tag.replace("-", "").isalnum()
        folder = folder / args.tag
    elif tuple(args.rows) != DEFAULT_MODELS or args.levels != [0, 10, 20, 50]:
        parser.error("Use --tag to keep custom grids separate")
    folder.mkdir(exist_ok=True, parents=True)
    if args.model:
        generate(args.model, source, folder, args.levels)
    else:
        for mode in ("mean", "channel"):
            if not args.detail_only:
                compose(source, folder, mode, False, args.rows, args.levels)
            compose(source, folder, mode, True, args.rows, args.levels)
        if args.errors:
            compose(source, folder, "channel", True, args.rows, args.levels, errors=True)


if __name__ == "__main__":
    main()
