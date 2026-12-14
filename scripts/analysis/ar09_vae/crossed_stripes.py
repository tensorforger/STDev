"""Cross the near-aligned FLUX.2 encoders and decoders to test detail retention at an eight-pixel period."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from detail import BASE, SOURCE
from noise import model_for
from pitch import OFFSETS, PHASES, analyze, patterns
from pitch import OUTPUT as PITCH
from texture import header

MODELS = ("flux2", "0129", "0134")
LABELS = {"flux2": "FLUX.2", "0129": "0129", "0134": "0134"}
FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "crossed"
IMAGE = DEV_DIRECTORY / "ar09_vae" / "images" / "crossed-stripes.png"
BINS = (-3, 0)


def truth() -> torch.Tensor:
    """Full-frame CPU RGB [1,3,1024,1024] in [0,1] of the fixed circuit board example."""
    with Image.open(SOURCE / "0841.png") as image:
        return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].float() / 255


def codes(model: torch.nn.Module, rgb: torch.Tensor) -> torch.Tensor:
    """Quantization-convolution output mean for [B,3,H,W] in [0,1] to raw [B,32,H/8,W/8]."""
    image = rgb.contiguous(memory_format=torch.channels_last) * 2 - 1
    if hasattr(model, "posterior"):
        return model.posterior(image)[0]
    return model.model.encode(image).latent_dist.mean.float()


def reconstruction(model: torch.nn.Module, signals: torch.Tensor) -> torch.Tensor:
    """Raw [B,32,h,w] means to clipped [B,3,8h,8w] RGB in [0,1]."""
    if hasattr(model, "reconstruct"):
        return model.reconstruct(signals).mul(0.5).add(0.5).clamp(0, 1)
    return model.model.decode(signals, return_dict=False)[0].mul(0.5).add(0.5).clamp(0, 1)


@torch.inference_mode()
def measure(encoder: str, smoke: bool) -> None:
    assert not torch.cuda.is_available()
    start = time.monotonic()
    destination = FOLDER / encoder
    model = model_for(encoder, "cpu")
    batch, basis = patterns()
    index = torch.tensor(
        [OFFSETS.index(offset) * PHASES + phase for offset in BINS for phase in range(PHASES)]
    )
    if smoke:
        for name in MODELS:
            source = model_for(name, "cpu")
            subset = batch[index[:2], :, :128, :128]
            x = codes(model, subset)
            output = reconstruction(source, x)
            assert output.shape == subset.shape and output.isfinite().all()
        return
    signals = torch.cat([codes(model, a) for a in batch[index].split(2)])
    original = truth()
    actual = codes(model, original)
    del model
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for decoder in MODELS:
        other = model_for(decoder, "cpu")
        output = torch.cat([reconstruction(other, x) for x in signals.split(2)])
        gains = analyze(output, basis[index]).view(len(BINS), PHASES, 3)
        restored = reconstruction(other, actual)
        rgb = restored.mul(255).round().byte()
        error = rgb.float() / 255 - original
        assert error.isfinite().all() and gains.isfinite().all()
        data = rgb[0].movedim(0, -1).numpy()
        crop = error[:, :, 32:288, 374:630]
        result = dict(
            encoder=encoder,
            decoder=decoder,
            offsets=BINS,
            gains=gains.tolist(),
            crop_psnr=float(-10 * crop.square().mean().log10()),
            psnr=float(-10 * error.square().mean().log10()),
        )
        if encoder == decoder:
            previous = torch.tensor(
                json.loads((PITCH / f"{encoder}.json").read_text())["values"], dtype=torch.float64
            )
            comparison = previous[[OFFSETS.index(i) for i in BINS]]
            change = float((gains - comparison).abs().max())
            with Image.open(BASE / encoder / "0841.png") as control:
                raw = np.asarray(control.convert("RGB"))
            result.update(
                max_gain_difference=change,
                max_byte_difference=int(np.abs(data.astype(float) - raw).max()),
                byte_mse=float(np.square(data.astype(float) - raw).mean()),
            )
        records.append(result)
        Image.fromarray(data).save(destination / f"{decoder}.png")
        print(
            encoder,
            decoder,
            "gains",
            gains.mean(1)[:, 1].tolist(),
            "dB",
            result["psnr"],
            result["crop_psnr"],
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        del other
    (destination / "records.json").write_text(json.dumps(records, indent=2, allow_nan=False))


def plot() -> None:
    image = Image.new("RGB", (1220, 1170), "#122539")
    draw = ImageDraw.Draw(image)
    header(draw, 27, 42, "Where does the eight-pixel pattern disappear?", 28, True)
    header(
        draw,
        27,
        83,
        "Axis 0841    /    CPU float32    /    256² native crops    /    encoders by row, decoders by column",
        18,
    )
    header(
        draw,
        27,
        119,
        "Each caption gives crop PSNR and retained contrast on a separate eight-pixel stripe test.",
        17,
    )
    with Image.open(SOURCE / "0841.png") as raw:
        source = raw.convert("RGB").crop((374, 32, 630, 288))
    image.paste(source.crop((0, 0, 256, 89)), (889, 14))
    header(draw, 1017, 120, "Original crop, top 89 rows", 15, anchor="mm")
    left, top = 265, 201
    for j, d in enumerate(MODELS):
        header(draw, left + j * 312 + 128, 165, LABELS[d] + " decoder", 19, True, anchor="mm")
    rows = []
    for i, encoder in enumerate(MODELS):
        folder = FOLDER / encoder
        records = json.loads((folder / "records.json").read_text())
        y = top + 318 * i
        header(draw, 23, y + 114, LABELS[encoder] + " encoder", 20, True)
        for j, (decoder, record) in enumerate(zip(MODELS, records, strict=True)):
            assert record["encoder"] == encoder and record["decoder"] == decoder
            with Image.open(folder / f"{decoder}.png") as file:
                region = file.convert("RGB").crop((374, 32, 630, 288))
            x = left + j * 312
            image.paste(region, (x, y))
            source_copy = np.asarray(source).astype(float)
            psnr = -10 * np.log10(np.square((np.asarray(region) - source_copy) / 255).mean())
            assert abs(psnr - record["crop_psnr"]) < 1e-4
            output = np.asarray(record["gains"])[:, :, 1].mean(1)
            percentage = round(100 * output[1], 1) + 0.0
            label = f"{psnr:.2f} dB     /     {percentage:.1f}%"
            header(draw, x + 128, y + 277, label, 18, anchor="mm")
            rows.append((x, y, np.asarray(region)))
            if i == j:
                assert record["max_gain_difference"] < 2e-4 and record["byte_mse"] < 0.005
            print(
                encoder,
                decoder,
                *np.round(
                    [
                        *output,
                        psnr,
                        record["psnr"],
                        record.get("max_gain_difference", 0),
                        record.get("byte_mse", 0),
                    ],
                    6,
                ).tolist(),
            )
    image.save(IMAGE)
    with Image.open(IMAGE) as result:
        for x, y, a in rows:
            assert np.array_equal(a, np.asarray(result.crop((x, y, x + 256, y + 256))))
    print(IMAGE, "9 tiles verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=MODELS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.encoder:
        measure(args.encoder, args.smoke)
    if args.plot:
        plot()
