"""Show matched posterior means, generated images and Steppe codes using the saved RGB bytes."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from fidelity import SOURCE, image_folder
from frozen_curve import IMAGES, PAIRS, PARENT, ROOT, payload, read
from texture import REGIONS, header

LABELS = {
    "kvae": "Released KVAE",
    "0133": "0133 original",
    "0140": "0140 · 10M",
    "0142": "0142 · 30M",
    "0141": "0141 · 10M",
    "0143": "0143 · 30M",
    "input": "Original photo",
}
BACKGROUND = "#112439"


def verified_save(
    canvas: Image.Image, checked: list[tuple[int, int, np.ndarray]], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    with Image.open(path) as file:
        data = np.asarray(file)
    for x, y, crop in checked:
        h, w = crop.shape[:2]
        np.testing.assert_array_equal(crop, data[y : y + h, x : x + w])
    print(path, len(checked), "verified", flush=True)


def generation() -> None:
    """One draw per class in the original sample order, matched within each DiT."""
    sections = [("kvae", 5), ("kvae", 30), ("0133", 5)]
    image = Image.new("RGB", (1572, 1504), BACKGROUND)
    draw = ImageDraw.Draw(image)
    header(draw, 22, 34, "Changing only the decoder on saved DiT samples", 30, True)
    header(
        draw,
        22,
        76,
        "Imagenette 128²    /    First draw of each class    /    FID on all 3,925 draws    /    Same codes within each set of three rows",
        19,
    )
    checked = []
    for group, (parent, minutes) in enumerate(sections):
        top = 104 + group * 462
        folder = ROOT / "generation" / f"{minutes:02d}min"
        source = read(folder / parent / "metrics.json")
        desc = "Released KVAE encoder" if parent == "kvae" else "0133 local encoder"
        header(
            draw,
            22,
            top + 22,
            f"{desc}     /     {minutes}-minute DiT     /     {source['steps']:,} updates",
            21,
            True,
        )
        for row, name in enumerate((parent, *PAIRS[parent])):
            record = read(folder / name / "metrics.json")
            for key in ["dit", "codes", "validation"]:
                assert source[key] == record[key]
            features = torch.load(
                folder / name / "features.pt", map_location="cpu", weights_only=True, mmap=True
            )
            labels = features["labels"].numpy()
            rows = [int(np.flatnonzero(labels == label)[0]) for label in range(10)]
            if row == 0:
                first = rows
            assert rows == first
            saved = np.load(folder / name / "samples.npy", mmap_mode="c")
            assert saved.shape == (3925, 128, 128, 3) and saved.dtype == np.uint8
            assert payload(torch.from_numpy(saved)) == record["rgb"]
            y = top + 46 + row * 134
            header(draw, 22, y + 47, LABELS[name], 20, True)
            header(draw, 22, y + 80, f"FID  {record['fid']:.2f}", 18)
            for column, i in enumerate(rows):
                x = 220 + column * 134
                crop = saved[i]
                image.paste(Image.fromarray(crop), (x, y))
                checked.append((x, y, crop))
    verified_save(image, checked, IMAGES / "generation.png")


def native(folder: Path, i: int) -> np.ndarray:
    """Read an unmodified official 1024² RGB byte image as a channels-last array."""
    with Image.open(folder / f"{i:04d}.png") as file:
        assert file.size == (1024, 1024)
        return np.array(file.convert("RGB"))


def axis(steppe: bool) -> None:
    """Compare native regions established before this experiment with verified per-image scores."""
    if steppe:
        names = ["input", "0133", "0141", "0143"]
        title = "One Steppe prediction, three local decoders"
        note = "Axis v1 1k    /    512 → 1024    /    Same 120-minute Steppe and 0133 encoder    /    Euler 30, shift 2, seed 0"
        regions = [
            (350, 289, 140, "Portrait"),
            (841, 374, 32, "Circuit"),
            *((i, x - 48, y - 48, label) for i, x, y, label in REGIONS),
        ]
        filename = "steppe.png"
        size = 256
        scale = 1
    else:
        names = [
            "input",
            *(name for source, children in PAIRS.items() for name in (source, *children)),
        ]
        title = "Reconstruction with a frozen KVAE encoder"
        note = "Axis v1 1k    /    1024² RGB    /    Posterior means    /    30 minutes per WiT decoder    /    Each group of three uses a single encoder"
        regions = REGIONS
        filename = "roundtrip.png"
        size = 160
        scale = 2
    width = 134 + (size * scale + 12) * len(names)
    pitch = size * scale + 44
    image = Image.new("RGB", (width, 184 + len(regions) * pitch + 38), BACKGROUND)
    draw = ImageDraw.Draw(image)
    header(draw, 18, 32, title, 29, True)
    header(draw, 18, 74, note, 18)
    checked = []
    for column, name in enumerate(names):
        x = 126 + (size * scale + 12) * column
        center = x + size * scale // 2
        header(draw, center, 120, LABELS[name], 20, True, "mm")
        if name == "input":
            folder = SOURCE
            header(draw, center, 153, "Axis reference", 17, False, "mm")
        else:
            folder = ROOT / "steppe" / name / "images" if steppe else image_folder(name)
            metrics = read(folder.parent / "metrics.json")
            values = read(folder.parent / "per_image.json")
            if steppe:
                if column == 1:
                    predictions = metrics["settings"]["predictions"]
                assert metrics["settings"]["predictions"] == predictions
            else:
                parent = PARENT.get(name, name)
                assert parent in PAIRS
            header(
                draw,
                center,
                153,
                f"patch_fid   {metrics['quality']['patch_fid']:.4f}",
                17,
                False,
                "mm",
            )
        for row, (i, left, top, label) in enumerate(regions):
            y = 184 + row * pitch
            if column == 0:
                header(draw, 14, y + size * scale // 2 - 14, label, 18, True)
                header(draw, 14, y + size * scale // 2 + 16, f"{i:04d}", 17)
            data = native(folder, i)
            if name != "input":
                target = native(SOURCE, i)
                mse = np.mean(
                    (
                        (data.astype(np.float32) / 255).astype(np.float64)
                        - (target.astype(np.float32) / 255).astype(np.float64)
                    )
                    ** 2
                )
                psnr = float(-10 * np.log10(max(mse, 1e-12)))
                assert (
                    values["sample_names"][i] == f"{i:04d}" and abs(psnr - values["psnr"][i]) < 1e-5
                )
                detail = f"{psnr:.2f} dB"
            else:
                detail = f"x {left}    y {top}"
            crop = data[top : top + size, left : left + size]
            assert crop.shape == (size, size, 3)
            if scale > 1:
                crop = np.repeat(np.repeat(crop, scale, axis=0), scale, axis=1)
            image.paste(Image.fromarray(crop), (x, y))
            checked.append((x, y, crop))
            header(draw, center, y + size * scale + 19, detail, 16, False, "mm")
    zoom = "Native 256² crops" if steppe else "160² crops enlarged 2× with nearest neighbors"
    header(
        draw,
        18,
        image.height - 24,
        f"{zoom}. PSNR below each crop is for the full photograph. FID uses all 1,000 photographs.",
        16,
    )
    verified_save(image, checked, IMAGES / filename)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="+", choices=("roundtrip", "steppe", "generation"))
    args = parser.parse_args()
    for panel in args.panels:
        if panel == "generation":
            generation()
        else:
            axis(panel == "steppe")


if __name__ == "__main__":
    main()
