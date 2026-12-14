"""Show native details on challenging Axis photographs, using CPU float32 throughout."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import decode, encode, model_for

ROWS = [
    (841, 204, 89, "Circuit traces"),
    (292, 336, 433, "Night signs"),
    (567, 352, 352, "Bark"),
    (454, 224, 283, "Water droplets"),
    (350, 222, 65, "Portrait"),
]
SOURCE = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_flux2_2x" / "ground_truth"
BASE = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "details_cpu"
SIZE = 320


@torch.inference_mode()
def measure(name: str) -> None:
    assert not torch.cuda.is_available()
    model = model_for(name, "cpu")
    assert all(weight.device.type == "cpu" for weight in model.parameters())
    output = BASE / name
    output.mkdir(exist_ok=True, parents=True)
    for index, *_ in ROWS:
        path = SOURCE / f"{index:04d}.png"
        rgb = (
            torch.from_numpy(np.array(Image.open(path).convert("RGB")))
            .permute(2, 0, 1)
            .float()[None]
            / 255
        )
        z = encode(model, rgb)
        assert z.shape == (1, 32, 128, 128) and z.dtype == torch.float32 and z.device.type == "cpu"
        prediction = decode(model, z)
        assert (
            prediction.shape == rgb.shape
            and prediction.isfinite().all()
            and prediction.device.type == "cpu"
        )
        pixels = prediction[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().numpy()
        Image.fromarray(pixels).save(output / path.name)
        print(name, index, flush=True)


def draw(names: list[str], errors: bool) -> None:
    pad, spacing, top, labels = 18, 6, 116, 34
    width = pad * 2 + (len(names) + 1) * (SIZE + spacing) - spacing
    height = top + len(ROWS) * (SIZE + labels) + 43
    image = Image.new("RGB", (width, height), "#101922")
    pen = ImageDraw.Draw(image)

    def title(
        x: int, y: int, text: str, scale: int = 16, muted: bool = False, anchor: str = "lm"
    ) -> None:
        face = "DejaVuSans.ttf" if muted else "DejaVuSans-Bold.ttf"
        pen.text(
            (x, y),
            text,
            fill="#b7cdd9" if muted else "#f2f6fa",
            font=ImageFont.truetype(face, scale),
            anchor=anchor,
        )

    title(pad, 28, "Detail errors at 4× amplitude" if errors else "Fine detail on Axis images", 27)
    title(width - pad, 28, "CPU float32   /   1024² RGB   /   Native 320 px crops", 16, True, "rm")
    subtitle = (
        "Gray means no change. Error colors show the signed difference from the source."
        if errors
        else "Each VAE sees the full image. These crops come from the same coordinates, with no resizing."
    )
    title(pad, 61, subtitle, 17, True)
    columns = ["Source", *names]
    for j, name in enumerate(columns):
        title(
            pad + j * (SIZE + spacing) + SIZE // 2,
            97,
            "FLUX.2 full" if name == "flux2" else name,
            19,
            False,
            "mm",
        )
    expected = []
    for i, (index, left, upper, subject) in enumerate(ROWS):
        path = f"{index:04d}.png"
        original = np.array(Image.open(SOURCE / path).convert("RGB"))
        for j, name in enumerate(columns):
            x = pad + j * (SIZE + spacing)
            y = top + i * (SIZE + labels)
            label = f"{index:04d}   /   {subject}"
            if j:
                data = np.array(Image.open(BASE / name / path).convert("RGB"))
                difference = data.astype(np.float32) - original
                score = -10 * np.log10(np.mean((difference / 255) ** 2, dtype=np.float64))
                label = f"{score:.2f} dB"
                if errors:
                    data = (128 + 4 * difference).clip(0, 255).astype(np.uint8)
            else:
                data = original
            tile = data[upper : upper + SIZE, left : left + SIZE]
            assert tile.shape == (SIZE, SIZE, 3)
            image.paste(Image.fromarray(tile), (x, y))
            expected.append((x, y, tile.copy()))
            title(x + SIZE // 2, y + SIZE + 15, label, 15, True, "mm")
    title(
        pad,
        height - 22,
        "PSNR covers the full image after 8-bit rounding. Rows are selected examples. The ranked benchmark uses bf16 over all 1,000 images.",
        15,
        True,
    )
    directory = DEV_DIRECTORY / "ar09_vae" / "images"
    directory.mkdir(exist_ok=True, parents=True)
    tag = "axis-errors" if errors else "axis-details"
    destination = directory / (tag + "-" + "-".join(names) + ".png")
    image.save(destination)
    saved = np.array(Image.open(destination))
    for x, y, tile in expected:
        assert np.array_equal(tile, saved[y : y + SIZE, x : x + SIZE])
    print(destination, len(expected), "tiles verified")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--plot", nargs="+")
    args = parser.parse_args()
    if args.model:
        measure(args.model)
    if args.plot:
        assert len(args.plot) >= 3
        draw(args.plot, False)
        draw(args.plot, True)


if __name__ == "__main__":
    main()
