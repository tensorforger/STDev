"""Check partial 64-pixel windows against aligned controls on photographs and native draws."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, SOURCES_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from border_inputs import ORIGINAL, PARTIAL
from generated_check import EFFORTS, PHASE, ROOT, check, digest, models, save
from generated_inputs import SUITE
from photo_spots import EarlierDecoder

SIZES = (
    (1024, 1024),
    (1040, 1024),
    (1024, 1040),
    (1056, 1072),
    (768, 1344),
    (784, 1360),
    (1056, 1056),
)
SIDES = ("top", "bottom", "left", "right")
FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "borders"


def photographs() -> list[Path]:
    """Use the same eight source photographs as the earlier Steppe border diagnostic."""
    files = []
    for directory in sorted((SOURCES_DIRECTORY / "axis-v1_1k").iterdir()):
        if directory.is_dir():
            for filename in sorted(directory.glob("*.jpg")):
                with Image.open(filename) as image:
                    if min(image.size) >= 4096:
                        files.append(filename)
                        break
    if len(files) != 8:
        raise ValueError(files)
    return files


def profile(delta: Tensor) -> dict:
    """Summarize signed RGB error [1,3,H,W] in 0–255 units, excluding the corner regions."""
    if delta.ndim != 4 or delta.shape[:2] != (1, 3) or min(delta.shape[-2:]) < 256:
        raise ValueError(delta.shape)
    x = delta[0].float()
    y = x.transpose(1, 2)

    def by_side(v: Tensor) -> Tensor:
        """Reduce a [3,H,W] error in RGB levels to [64,4] channels RGB and mean absolute."""
        rgb = v[:, :64, 64:-64]
        return torch.cat((rgb.mean(-1), rgb.abs().mean((0, 2), keepdim=False)[None]), dim=0).T

    summaries = torch.stack([by_side(v) for v in (x, x.flip(1), y, y.flip(1))])
    inner = summaries[:, 32:64].mean(1)
    result = {"mae": float(delta.abs().mean()), "inner": inner[:, 3].tolist()}
    for side in (4, 16):
        difference = summaries[:, :side].mean(1) - inner
        result[f"excess_{side}"] = difference[:, 3].tolist()
        result[f"blue_red_{side}"] = (difference[:, 2] - difference[:, 0]).tolist()
    return result


def photo_rows(source: str, decoders: dict, weights: dict, masked: bool) -> list[dict]:
    """Use the original image as the target of all clean-mean decoder comparisons."""
    rows = []
    stock = decoders["stock"]
    earlier = EarlierDecoder("cuda") if source == "h3" else None
    if earlier:
        weights["translator"] = earlier.metadata
    for file in photographs():
        with Image.open(file) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        for height, width in SIZES:
            array = np.array(ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS))
            truth = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).cuda().float() / 255
            latent = stock.encode(truth)
            results = {"stock": stock.decode(latent)}
            if earlier:
                results["translator"] = earlier(latent[:, :, 0])
            for level in EFFORTS:
                results[level] = decoders[level].decode(latent, seed=917)
            scores = {k: profile((x.clamp(0, 1) - truth) * 255) for k, x in results.items()}
            saved = {}
            if (height, width) in ((1056, 1072), (1024, 1024), (1056, 1056)):
                directory = (
                    (FOLDER / "masked" if masked else FOLDER)
                    / source
                    / f"{height}x{width}"
                    / file.stem
                )
                directory.mkdir(parents=True, exist_ok=True)
                saved = {
                    key: save(pixels, directory, key)
                    for key, pixels in dict(target=truth, **results).items()
                }
            rows.append(
                dict(
                    name=file.stem,
                    width=width,
                    height=height,
                    sha256=hashlib.sha256(array).hexdigest(),
                    scores=scores,
                    files=saved,
                )
            )
        print("Scored", file.name, flush=True)
    return rows


def generated_rows(source: str, decoders: dict, weights: dict, masked: bool) -> list[dict]:
    """Measure each generated sample against stock under the identical latent and decoder draw."""
    records = []
    for i, pair in enumerate(zip(ORIGINAL, PARTIAL, strict=True)):
        for scene in pair:
            record = check(
                scene,
                source,
                SUITE.index(ORIGINAL[i]),
                decoders,
                weights,
                "selected",
                True,
                scene in PARTIAL or SUITE.index(scene) == 0,
                masked=masked,
            )
            base = ROOT / ("masked" if masked else "selected") / source / scene.name
            images = {}
            for label, expected in record["files"].items():
                path = base / (label + ".png")
                if digest(path) != expected:
                    raise ValueError(path)
                with Image.open(path) as image:
                    images[label] = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float()
            scores = {}
            for level in EFFORTS:
                for suffix in ("", "_mean", "_repeat"):
                    key = level + suffix
                    if key not in images:
                        continue
                    scores[key] = profile(
                        images[key] - images["stock_mean" if suffix == "_mean" else "stock"]
                    )
            records.append(
                dict(
                    name=scene.name,
                    width=scene.width,
                    height=scene.height,
                    scores=scores,
                    trial=record,
                )
            )
            print("Scored", scene.name, flush=True)
    return records


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("photos", "draws"))
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument("--masked", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    decoders, weights = models(args.source, "cuda", None, mask_partial=args.masked)
    photos = args.study == "photos"
    rows = (
        photo_rows(args.source, decoders, weights, args.masked)
        if photos
        else generated_rows(args.source, decoders, weights, args.masked)
    )
    result = dict(
        source=args.source,
        study=args.study,
        weights=weights,
        sides=SIDES,
        rows=rows,
        hff=None,
        seed=917 if photos else "917 + original index",
    )
    suffix = "_masked" if args.masked else ""
    if args.masked:
        result["mask_partial"] = True
    destination = PHASE / f"borders_{args.study}_{args.source}{suffix}.json"
    temp = destination.with_suffix(".pending")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    temp.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
