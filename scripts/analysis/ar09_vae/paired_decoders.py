"""Visualize alignment of FLUX.2 and localized encoders with the two decoding paths."""

import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from localization import measured, psnr
from noise import load_images


@torch.inference_mode()
def main() -> None:
    originals = load_images("4klsdb", 18, 256)[[1, 3, 7, 10, 14, 16]]
    models = [measured(False, False, 0), measured(False, True, 8)]
    codes = [
        torch.cat(
            [
                vae.quant_conv(vae.encoder(chunk * 2 - 1)).chunk(2, dim=1)[0]
                for chunk in originals.split(2)
            ]
        )
        for vae in models
    ]

    def render(encoder: int, decoder: int) -> torch.Tensor:
        """Produce 6 FP32 RGB [N,3,256,256] aligned reconstructions clipped to [0,1]."""
        vae = models[decoder]
        return torch.cat(
            [
                (vae.decoder(vae.post_quant_conv(code)) * 0.5 + 0.5).clamp(0, 1)
                for code in codes[encoder].split(2)
            ]
        )

    columns = [
        ("Original", "4KLSDB 256 × 256", originals),
        ("Original pair", "Official small decoder", render(0, 0)),
        ("Only decoder local", "Original codes", render(0, 1)),
        ("Only encoder local", "Original decoder", render(1, 0)),
        ("Both local", "No further training", render(1, 1)),
    ]
    ink = "#182F49"
    muted = "#445F78"
    left = 22
    step = 272
    top = 142
    canvas = Image.new(
        "RGB", (left * 2 + step * len(columns) - 16, top + len(originals) * 290 + 36), "#F6F8FB"
    )
    pen = ImageDraw.Draw(canvas)
    normal = ImageFont.truetype("DejaVuSans.ttf", 16)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    pen.text(
        (left, 15),
        "How well do the original and local versions work together?",
        fill=ink,
        font=title,
    )
    pen.text(
        (left, 53),
        "FLUX.2 encoder and small decoder  /  CPU float32 posterior means  /  Local variants use fixed normalization statistics and 8 × 8 attention windows.",
        fill=muted,
        font=normal,
    )
    for index, (heading, subtitle, values) in enumerate(columns):
        x = left + index * step
        pen.text((x + 128, 94), heading, fill=ink, font=bold, anchor="mm")
        pen.text((x + 128, 120), subtitle, fill=muted, font=normal, anchor="mm")
        for row, image in enumerate(values):
            y = top + row * 290
            tile = Image.fromarray(image.mul(255).round().byte().permute(1, 2, 0).numpy())
            canvas.paste(tile, (x, y))
            if index:
                score = psnr(image[None], originals[row : row + 1])
                pen.text(
                    (x + 128, y + 270), f"{score:.2f} dB", anchor="mm", fill=muted, font=normal
                )
    pen.text(
        (left, canvas.height - 32),
        "Six fixed training crops, disjoint from calibration. Labels below each image give PSNR versus the original crop.",
        font=normal,
        fill=muted,
    )
    path = DEV_DIRECTORY / "ar09_vae" / "images" / "paired-localization.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    print(path)


if __name__ == "__main__":
    main()
