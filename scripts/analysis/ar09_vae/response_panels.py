"""Direct PNG comparisons of the same encoded or generated samples."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from fidelity import SOURCE, image_folder
from frozen_curve import ROOT as PREVIOUS
from frozen_curve import read
from frozen_panels import native
from response_controls import BASE, IMAGES, ROOT, START, TRIALS
from response_swap import combine, samples, shelf
from texture import REGIONS

INK = "#14253c"
MUTED = "#4c6176"
PAPER = "#f6f7f8"
TEAL = "#007469"
BRICK = "#a64121"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def put(canvas: Image.Image, pixels: torch.Tensor, left: int, top: int, size: int) -> None:
    """Paste an RGB byte tensor [H,W,3] as an integer zoom without filtering."""
    assert pixels.dtype == torch.uint8 and pixels.shape[-1] == 3
    view = Image.fromarray(pixels.contiguous().numpy())
    assert view.width == view.height and size % view.width == 0
    canvas.paste(view.resize((size, size), Image.Resampling.NEAREST), (left, top))


def save(canvas: Image.Image, name: str) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    file = IMAGES / name
    canvas.save(file)
    with Image.open(file) as check:
        np.testing.assert_array_equal(np.array(check), np.array(canvas))
    print(file, canvas.size, flush=True)


def swaps(name: str, device: str) -> None:
    ref, classes, info = samples(BASE)
    student, order, other = samples(name)
    assert torch.equal(order, classes) and info["codes"] == other["codes"]
    selected = [(classes == k).nonzero().flatten()[0].item() for k in (1, 4, 5, 8, 9)]
    cases = ("teacher", "student", "match_power", "teacher_detail", "teacher_coarse")
    titles = (f"{BASE} original", f"{name} WiT", "Boost detail", f"{BASE} detail", f"{BASE} coarse")
    columns = []
    canvas = Image.new("RGB", (1376, 1550), PAPER)
    pen = ImageDraw.Draw(canvas)
    pen.text(
        (28, 20),
        "How much does the decoder change a generated image?",
        font=font(31, True),
        fill=INK,
    )
    pen.text(
        (29, 68),
        f"One 0133 DiT   /   3,925 Imagenette samples   /   fixed codes   /   {device.upper()} FID and class accuracy",
        font=font(19),
        fill=MUTED,
    )
    for col, (case, title) in enumerate(zip(cases, titles, strict=True)):
        record = read(shelf(device) / name / case / "metrics.json")
        assert record["codes"] == info["codes"] and record["device"] == device
        columns.append(
            combine(ref[selected], student[selected], case, record["stats"], record["top_boost"])
        )
        x = 28 + col * 265
        color = TEAL if col in (0, 3) else BRICK if col == 1 else INK
        pen.text((x, 113), title, font=font(21, True), fill=color)
        pen.text(
            (x, 146),
            f"FID {record['fid']:.2f}   /   {record['class_accuracy']:.1%}",
            font=font(18),
            fill=INK,
        )
        for row, image in enumerate(columns[-1]):
            put(canvas, image, x, 184 + row * 264, 256)
    pen.text(
        (29, 1512),
        "Columns 3–5 modify the WiT output. Each row uses one draw, shown at 2× scale. Detail is the residual after a five-tap blur.",
        font=font(17),
        fill=MUTED,
    )
    save(canvas, f"dit-swaps-{name}-{device}.png")


def generation() -> None:
    names = (BASE, START, *TRIALS)
    images = []
    canvas = Image.new("RGB", (1641, 1550), PAPER)
    pen = ImageDraw.Draw(canvas)
    pen.text((28, 20), "Identical DiT codes through six decoders", font=font(32, True), fill=INK)
    pen.text(
        (29, 67),
        "0133 DiT at 15,136 updates   /   3,925 Imagenette generations   /   24 Euler steps   /   FID and nearest-class accuracy",
        font=font(19),
        fill=MUTED,
    )
    for col, name in enumerate(names):
        pixels, classes, record = samples(name)
        if not col:
            selected = [(classes == k).nonzero().flatten()[0].item() for k in (1, 4, 5, 8, 9)]
            common = record["codes"]
        assert common == record["codes"]
        images.append(pixels[selected])
        x = 28 + col * 265
        description = ("original", "start", "frozen", "gradual", "Gaussian", "denoised")[col]
        pen.text(
            (x, 113), f"{name}   {description}", font=font(20, True), fill=TEAL if col == 0 else INK
        )
        pen.text(
            (x, 146),
            f"FID {record['fid']:.2f}   /   {record['class_accuracy']:.1%}",
            font=font(18),
            fill=INK,
        )
        for row, image in enumerate(images[-1]):
            put(canvas, image, x, 184 + row * 264, 256)
    pen.text(
        (29, 1512),
        "The four continuations use different training targets. Each row shows the first sample of its intended class at 2× scale.",
        font=font(17),
        fill=MUTED,
    )
    save(canvas, "dit-fixed.png")


def axis(steppe: bool, conditioned: bool = False) -> None:
    """Compare the preselected Axis crops and verify that each PNG matches its official PSNR."""
    names = ("input", BASE, START, *TRIALS)
    if steppe:
        regions = [
            (350, 289, 140, "Portrait"),
            (841, 374, 32, "Circuit"),
            *((i, x - 48, y - 48, label) for i, x, y, label in REGIONS),
        ]
        title = "One Steppe prediction through six local decoders"
        caption = "Axis v1 1k   /   512 → 1024   /   0133 encoder and 120-minute Steppe   /   30 Euler steps, shift 2, seed 0, no HFF"
        if conditioned:
            title = "The same Steppe model with each encoder and decoder pair"
            caption = "Axis v1 1k   /   512 → 1024   /   120-minute 0133 Steppe with original scaling   /   30 Euler steps, shift 2, seed 0, no HFF"
        side = 256
        zoom = 1
    else:
        regions = REGIONS
        title = "Reconstructing the same photos after continuation"
        caption = "Axis v1 1k   /   1024² RGB   /   Each VAE uses its own encoder and decoder   /   Posterior means, raw weights, no HFF"
        side = 160
        zoom = 2
    size = side * zoom
    canvas = Image.new(
        "RGB", (137 + len(names) * (size + 10), 233 + len(regions) * (size + 14)), PAPER
    )
    pen = ImageDraw.Draw(canvas)
    pen.text((28, 20), title, font=font(33, True), fill=INK)
    pen.text((29, 74), caption, font=font(21), fill=MUTED)
    for col, name in enumerate(names):
        x = 114 + col * (size + 10)
        desc = (
            "Source photo",
            "0133 original",
            "0141 start",
            "0144 frozen",
            "0145 gradual",
            "0146 Gaussian",
            "0147 denoised",
        )[col]
        pen.text((x, 119), desc, font=font(21, True), fill=TEAL if col == 1 else INK)
        if name == "input":
            folder = SOURCE
        else:
            folder = (
                ((PREVIOUS if name in (BASE, START) else ROOT) / "steppe" / name / "images")
                if steppe
                else image_folder(name)
            )
            if conditioned and name in TRIALS[1:]:
                folder = ROOT / "conditioned" / name / "images"
            scores = read(folder.parent / "per_image.json")
            quality = read(folder.parent / "metrics.json")["quality"]
            pen.text((x, 151), f"patch_fid  {quality['patch_fid']:.4f}", font=font(18), fill=INK)
        for row, (idx, left, top, label) in enumerate(regions):
            y = 189 + row * (size + 14)
            if not col:
                pen.text((19, y + size // 2 - 24), label, font=font(17, True), fill=INK)
                pen.text((19, y + size // 2 + 6), f"{idx:04d}", font=font(17), fill=MUTED)
            array = native(folder, idx)
            if name != "input":
                target = native(SOURCE, idx)
                delta = (array.astype(np.float32) / 255).astype(np.float64) - (
                    target.astype(np.float32) / 255
                ).astype(np.float64)
                psnr = -10 * np.log10(max((delta**2).mean(), 1e-12))
                assert (
                    scores["sample_names"][idx] == f"{idx:04d}"
                    and abs(psnr - scores["psnr"][idx]) < 1e-5
                )
            patch = torch.from_numpy(array[top : top + side, left : left + side])
            put(canvas, patch, x, y, size)
    note = (
        "Native 256×256 crops." if steppe else "160×160 crops enlarged 2× with nearest neighbors."
    )
    pen.text(
        (29, canvas.height - 36),
        note + "  Scores use the full set of 1,000 photographs. Lower patch_fid is better.",
        font=font(18),
        fill=MUTED,
    )
    filename = "steppe-fixed.png" if steppe else "axis.png"
    save(canvas, "steppe-paired.png" if conditioned else filename)


def response(index: int, left: int, top: int) -> None:
    """Compare predicted and reference RGB changes using the exact same precomputed latent edits."""
    names = (BASE, START, *TRIALS)
    axis = read(ROOT / "edits" / "data.json")["rows"][index]
    titles = (
        "Original decode",
        "10% white ×12",
        "Denoised ×5",
        "Steppe ×5",
        "Steppe output",
        "Response error ×8",
    )
    canvas = Image.new("RGB", (1788, 1805), PAPER)
    pen = ImageDraw.Draw(canvas)
    pen.text(
        (26, 22),
        "How each decoder responds to the same latent edits",
        font=font(33, True),
        fill=INK,
    )
    pen.text(
        (27, 72),
        f"Axis {axis:04d}   /   256² crop   /   Fixed 0133 codes   /   Gray marks no RGB change in the amplified difference columns",
        font=font(21),
        fill=MUTED,
    )
    for col, title in enumerate(titles):
        pen.text((166 + col * 266, 124), title, font=font(21, True), fill=INK)
    for row, name in enumerate(names):
        sample = torch.load(
            ROOT / "edits" / "examples" / f"{name}_{index:03d}.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert all(x.shape == (3, 1024, 1024) for x in sample.values())
        data = {
            k: t[:, top : top + 256, left : left + 256].permute(1, 2, 0) * 255
            for k, t in sample.items()
        }
        y = 168 + row * 264
        desc = ("original", "start", "frozen", "gradual", "Gaussian", "denoised")[row]
        pen.text((30, y + 103), name, font=font(22, True), fill=TEAL if row == 0 else INK)
        pen.text((30, y + 136), desc, font=font(19), fill=MUTED)
        resp = data["full"] - data["clean"]
        if not row:
            target = resp.clone()
        views = (
            data["clean"],
            128 + 12 * (data["white"] - data["clean"]),
            128 + 5 * (data["short"] - data["clean"]),
            128 + 5 * resp,
            data["full"],
            128 + 8 * (resp - target),
        )
        for col, x in enumerate(views):
            put(canvas, x.clamp(0, 255).round().byte(), 166 + col * 266, y, 256)
    pen.text(
        (28, 1760),
        "Columns 2–4 measure the change from each decoder’s clean output. The last column subtracts the original 0133 decoder’s Steppe response.",
        font=font(19),
        fill=MUTED,
    )
    save(canvas, f"edits-{axis:04d}.png")


def posterior() -> None:
    """Compare mean decoding and paired posterior draws with original and restored variances."""
    data = read(ROOT / "posterior.json")
    saved = torch.load(ROOT / "posterior_examples.pt", map_location="cpu", weights_only=True)
    fixed = read(ROOT / "restore_variance.json")["records"]
    restored = torch.load(ROOT / "restored_examples.pt", map_location="cpu", weights_only=True)
    names = (BASE, START, *TRIALS)
    titles = ("Posterior mean", "Sample", "Restored head", "0133 variance")
    canvas = Image.new("RGB", (1256, 1915), PAPER)
    pen = ImageDraw.Draw(canvas)
    pen.text((28, 20), "Sampling the posterior after encoder tuning", font=font(32, True), fill=INK)
    pen.text(
        (29, 73),
        "Identical noise draws   /   CPU float32   /   PSNR averaged over 24 4KLSDB crops of 256²   /   Higher is better",
        font=font(20),
        fill=MUTED,
    )
    for col, title in enumerate(titles):
        pen.text((158 + col * 270, 122), title, font=font(21, True), fill=INK)
    for row, name in enumerate(names):
        y = 168 + row * 282
        desc = ("original", "start", "frozen", "gradual", "Gaussian", "denoised")[row]
        pen.text((26, y + 102), name, font=font(22, True), fill=INK)
        pen.text((26, y + 134), desc, font=font(19), fill=MUTED)
        for col, key in enumerate(("means", "samples", "restored", "reference_sigma")):
            x = 158 + col * 270
            if key == "restored" and name not in fixed:
                pen.text((x + 14, y + 116), "Original head intact", font=font(18), fill=MUTED)
                continue
            if key == "restored":
                score = fixed[name]["restored"]["psnr"]
                tensor = restored[name]
            else:
                score = data["records"][name][key]
                tensor = saved[name][key]
            put(canvas, tensor[0].permute(1, 2, 0), x, y, 256)
            pen.text(
                (x + 128, y + 268),
                f"{score:.2f} dB",
                anchor="mm",
                font=font(17, True),
                fill=BRICK if score < 24 else TEAL,
            )
    pen.text(
        (29, 1872),
        "Restoring only the 32 outputs that predict log variance leaves the tuned mean unchanged. Last column uses the full original encoder for variance.",
        font=font(15),
        fill=MUTED,
    )
    save(canvas, "posterior.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["swap", "generation", "axis", "steppe", "paired", "edits", "posterior"]
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--name", choices=(START, *TRIALS), default=START)
    args = parser.parse_args()
    if args.task == "swap":
        swaps(args.name, args.device)
    elif args.task == "generation":
        generation()
    elif args.task == "posterior":
        posterior()
    elif args.task in ("axis", "steppe", "paired"):
        axis(args.task != "axis", args.task == "paired")
    else:
        response(8, 331, 111)
        response(103, 316, 262)
