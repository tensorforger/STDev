"""Audit per-image gains and show fixed percentiles of the Axis 1k PSNR difference."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fidelity import SOURCE, image_folder
from noise import model_for

INK = "#142B46"
MUTED = "#4C647B"
PAPER = "#F5F8FB"
LABELS = {"flux2": "FLUX.2 full", "flux2_small": "FLUX.2 small", "kvae": "KVAE-2D-3.0"}


def stats(model: str, reference: str) -> tuple[dict, np.ndarray, list[str]]:
    first, second = [
        json.loads((image_folder(name).parent / "per_image.json").read_text())
        for name in (reference, model)
    ]
    names = first["sample_names"]
    assert len(names) == 1000 and names == second["sample_names"]
    result = {}
    for key in ("psnr", "ciede2000", "mse"):
        delta = np.array(second[key]) - np.array(first[key])
        positive = delta if key == "psnr" else -delta
        result[key] = dict(
            change=float(delta.mean()),
            median=float(np.median(delta)),
            se=float(delta.std(ddof=1) / np.sqrt(len(delta))),
            percentiles=np.percentile(delta, [0, 5, 50, 95, 100]).tolist(),
            better=int((positive > 0).sum()),
            worst=names[positive.argmin()],
            best=names[positive.argmax()],
        )
    return result, np.array(second["psnr"]) - np.array(first["psnr"]), names


def read_image(folder: Path, name: str) -> np.ndarray:
    """Load an RGB image as [1024,1024,3] float32 in byte units."""
    with Image.open(folder / f"{name}.png") as image:
        result = np.array(image.convert("RGB"), dtype=np.float32)
    assert result.shape == (1024, 1024, 3)
    return result


@torch.no_grad()
def render(name: str, indices: list[int]) -> dict[str, np.ndarray]:
    """Recreate unsaved benchmark batches and check each PSNR against the original."""
    record = json.loads((image_folder(name).parent / "per_image.json").read_text())
    output = {}
    network = model_for(name, "cuda")
    for start in sorted({int(index) // 4 * 4 for index in indices}):
        names = record["sample_names"][start : start + 4]
        rgb = np.stack([read_image(SOURCE, item) for item in names]).astype(np.uint8)
        x = torch.from_numpy(rgb).cuda().permute(0, 3, 1, 2).float() / 255
        y = network.decode(network.encode(x).float()).clamp(0, 1).mul(255).round().div(255)
        scores = -10 * (x.double() - y.double()).square().mean((1, 2, 3)).log10()
        expected = torch.tensor(
            record["psnr"][start : start + 4], dtype=torch.float64, device="cuda"
        )
        torch.testing.assert_close(scores, expected, rtol=0.0, atol=1e-5)
        for key, image in zip(names, y, strict=True):
            if key in (record["sample_names"][i] for i in indices):
                output[key] = image.mul(255).round().permute(1, 2, 0).cpu().numpy()
    return output


def sheet(model: str, reference: str) -> None:
    summary, delta, names = stats(model, reference)
    order = delta.argsort()
    fractions = [0, 10, 50, 90, 100]
    indices = [order[round(p * (len(order) - 1) / 100)] for p in fractions]
    earlier_crops = render(reference, indices)
    newer_crops = render(model, indices)
    left, top, step = 177, 168, 268
    canvas = Image.new("RGB", (left + step * 5 + 10, top + step * 5 + 76), PAPER)
    pen = ImageDraw.Draw(canvas)
    normal = ImageFont.truetype("DejaVuSans.ttf", 16)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    earlier = LABELS.get(reference, reference)
    newer = LABELS.get(model, model)
    pen.text((17, 12), f"{newer} versus {earlier} on Axis v1 1k", font=title, fill=INK)
    pen.text(
        (17, 52),
        f"Higher PSNR on {summary['psnr']['better']:,} of 1,000 images    /    Mean difference {delta.mean():+.2f} dB    /    Lower ΔE00 on {summary['ciede2000']['better']:,} images    /    1024 × 1024 RGB, posterior means",
        font=normal,
        fill=MUTED,
    )
    for row, (label, note) in enumerate(
        [
            ("Source", "Native pixels"),
            (earlier, "Roundtrip"),
            (newer, "Roundtrip"),
            (earlier, "Absolute error ×8"),
            (newer, "Absolute error ×8"),
        ]
    ):
        y = top + step * row + 104
        pen.text((17, y), label, font=bold, fill=INK)
        pen.text((17, y + 32), note, font=normal, fill=MUTED)
    for col, (percentile, index) in enumerate(zip(fractions, indices, strict=True)):
        name = names[index]
        source = read_image(SOURCE, name)
        base = earlier_crops[name]
        local = newer_crops[name]
        error = np.square(local - source) - np.square(base - source)
        patches = error.reshape(4, 256, 4, 256, 3).mean(axis=(1, 3, 4))
        row, column = np.unravel_index(abs(patches).argmax(), patches.shape)
        start = left + step * col
        x = start + 128
        header = {0: "Largest loss", 50: "Median", 100: "Largest gain"}.get(
            percentile, f"{percentile}th percentile"
        )
        if percentile == 0 and delta[index] >= 0:
            header = "Smallest gain"
        pen.text((x, 100), header, font=bold, fill=INK, anchor="mm")
        pen.text(
            (x, 129), f"#{name}   {delta[index]:+.2f} dB", font=normal, fill=MUTED, anchor="mm"
        )
        for i, raw in enumerate(
            [source, base, local, 8 * abs(base - source), 8 * abs(local - source)]
        ):
            region = raw[256 * row : 256 * (row + 1), 256 * column : 256 * (column + 1)]
            tile = Image.fromarray(np.clip(region, 0, 255).astype(np.uint8))
            canvas.paste(tile, (start, top + step * i))
    pen.text(
        (17, canvas.height - 64),
        "Columns are ranked by whole-image PSNR change. Each shows the 256 × 256 patch with the largest absolute change in MSE among 16 non-overlapping patches.",
        font=normal,
        fill=MUTED,
    )
    pen.text(
        (17, canvas.height - 36),
        "Error rows show the absolute RGB difference from the source multiplied by eight, clipped to 255. No additional noise was applied.",
        font=normal,
        fill=MUTED,
    )
    path = DEV_DIRECTORY / "ar09_vae" / "images" / f"axis-{model}-vs-{reference}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--reference", default="flux2")
    parser.add_argument("--sheet", action="store_true")
    args = parser.parse_args()
    output = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "paired"
    output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        result, _, _ = stats(model, args.reference)
        print(
            model,
            *(
                f"{row['change']:+.6f} {row['better']}/1000 worst {row['worst']}"
                for row in result.values()
            ),
        )
        (output / f"{model}_vs_{args.reference}.json").write_text(json.dumps(result, indent=2))
        if args.sheet:
            sheet(model, args.reference)


if __name__ == "__main__":
    main()
