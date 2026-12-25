"""Replay untouched generated H3 and FLUX.2 Klein codes through the published node library."""

import argparse
import gc
import json
import sys
from pathlib import Path

import cv2
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment import COMMIT, OUTPUT, RELEASE, PublicPipe, public, sha256, write

GENERATED = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/generated"
GALLERY = OUTPUT / "generated"
SOURCE = {"h3image": "h3", "flux2": "flux"}


def native(path: Path, source: str) -> tuple[Tensor, Tensor, dict]:
    """Return the public CPU latent BCHW and native decoded GPU RGB [1,3,H,W] in unit range."""
    previous = GENERATED / "selected" / SOURCE[source] / path.stem
    record = json.loads((previous / "review.json").read_text())
    with safe_open(path, framework="pt") as data:
        trial = json.loads(data.metadata()["trial"])
        code = public(source, data.get_tensor("codes"))
    if (
        dict(trial, sha256=sha256(path)) != record["settings"]["trial"]
        or sha256(previous / "stock.png") != record["files"]["stock"]
    ):
        raise ValueError(path)
    image = cv2.imread(str(previous / "stock.png"), cv2.IMREAD_COLOR)
    if image.shape != (trial["height"], trial["width"], 3):
        raise ValueError(image.shape)
    pixels = (
        torch.tensor(image[:, :, ::-1].copy(), device="cuda").permute(2, 0, 1)[None].float() / 255
    )
    return code, pixels, trial


def crop_locations(image: Tensor, factor: int) -> dict:
    """Fixed center, quiet, and detailed 512² output crops chosen from native unit RGB [1,3,H,W]."""
    side = 512 // factor
    stride = side // 4
    height, width = image.shape[2:]
    local = functional.avg_pool2d(image, 5, 1, 2, count_include_pad=False)
    detail = functional.avg_pool2d((image - local).abs().mean(1, keepdim=True), side, stride)
    result = dict(center=((height - side) // 2, (width - side) // 2))
    for label, i in (("flat", int(detail.argmin())), ("detail", int(detail.argmax()))):
        y, x = divmod(i, detail.shape[-1])
        result[label] = (y * stride, x * stride)
    return result


def write_image(path: Path, pixels: Tensor) -> None:
    """Store one unit RGB [1,3,H,W] result losslessly in byte space."""
    array = pixels[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    if not cv2.imwrite(str(path), array[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(path)


def export_images(folder: Path, pixels: Tensor, spots: dict, factor: int, original: bool) -> None:
    """One aspect-preserving overview and three spatially matched crops of unit RGB [1,3,H,W]."""
    folder.mkdir(exist_ok=True, parents=True)
    ratio = 800 / max(pixels.shape[-2:])
    thumbnail = functional.interpolate(pixels, scale_factor=ratio, mode="area")
    write_image(folder / "scene.png", thumbnail)
    for key, (y, x) in spots.items():
        size = 512 // factor if original else 512
        if not original:
            x *= factor
            y *= factor
        window = pixels[:, :, y : y + size, x : x + size]
        if original:
            window = functional.interpolate(window, (512, 512), mode="bicubic", align_corners=False)
        write_image(folder / (key + ".png"), window)


def diagnostics(reference: Tensor, result: Tensor, scale: int) -> dict:
    """Compare output [1,3,sH,sW] to native decode [1,3,H,W], both in unit RGB, with no HR reference."""
    aligned = functional.avg_pool2d(result, scale)
    error = (aligned - reference) * 255

    def average(values: Tensor) -> Tensor:
        """Block means of a [1,3,H,W] tensor at native stride 16."""
        return functional.avg_pool2d(values, 16)

    variance = (average(reference.square()) - average(reference).square()).mean(1).clamp_min(0)
    flat = variance < (6.0 / 255) ** 2
    offsets = average(error)
    chroma = offsets.amax(1) - offsets.amin(1)
    edges = result.diff(dim=-1, append=result[:, :, :, -1:]) * 255
    activity = functional.avg_pool2d(edges.square(), scale * 16).mean(1)
    return dict(
        rms=float(error.square().mean().sqrt()),
        low_rms=float(offsets.square().mean().sqrt()),
        chroma_99=float(chroma.quantile(0.99)),
        gradient_rms=float(edges.square().mean().sqrt()),
        flat_activity=float(activity[flat].mean().sqrt()) if flat.any() else None,
        flat_fraction=float(flat.float().mean()),
        clipped=float(((result <= 0) | (result >= 1)).float().mean()),
    )


@torch.inference_mode()
def benchmark(
    settings: argparse.Namespace, source: str, size: int, calls: int, factor: int, kind: str
) -> None:
    files = sorted((GENERATED / SOURCE[source] / "latents").glob("*.safetensors"))
    if len(files) != 40:
        raise ValueError((source, len(files)))
    model = PublicPipe(source, size, calls, factor, kind, settings.release)
    name = f"{kind}_{calls}_{size}" + (f"_{settings.label}" if settings.label else "")
    completed = []
    for index, path in enumerate(files):
        if settings.scenes and path.stem not in settings.scenes:
            continue
        codes, original, trial = native(path, source)
        dimensions = tuple(factor * side for side in original.shape[-2:])
        if max(dimensions) > settings.limit:
            continue
        folder = GALLERY / source / f"{factor}x" / path.stem
        directory = folder / name
        dest = directory / "scores.json"
        identity = dict(
            source=source,
            scale=factor,
            kind=kind,
            size=size,
            calls=calls,
            name=path.stem,
            model=name,
            latent=sha256(path),
            seed=index,
            files=model.files,
            revision=COMMIT,
        )
        if dest.exists():
            item = json.loads(dest.read_text())
            if item["identity"] != identity:
                raise ValueError(f"Use a new --label for {dest}")
            completed.append(item)
            continue
        torch.cuda.reset_peak_memory_stats()
        output = model.decode(model.latents(codes, index))
        if not output.isfinite().all() or output.shape != (1, 3, *dimensions):
            raise ValueError((source, path.stem, output.shape, dimensions))
        pixels = output.clamp(0, 1)
        scores = diagnostics(original, pixels, factor)
        locations = crop_locations(original, factor)
        if not (folder / "native/detail.png").exists():
            export_images(folder / "native", original, locations, factor, True)
        export_images(directory, pixels, locations, factor, False)
        item = dict(
            identity=identity,
            scores=scores,
            generation=trial,
            crops=locations,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        write(dest, item)
        completed.append(item)
        print(
            source,
            name,
            factor,
            path.stem,
            round(scores["low_rms"], 3),
            round(item["peak_gib"], 2),
            flush=True,
        )
        del pixels, output
    if not completed:
        raise ValueError(f"No eligible scenes found for {source} {factor}x")
    print("completed", source, name, factor, len(completed), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases", nargs="+", required=True, help="source:size:factor:control|candidate[:calls]"
    )
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--label", default="")
    parser.add_argument("--limit", type=int, default=4096)
    settings = parser.parse_args()
    cv2.setNumThreads(1)
    for case in settings.cases:
        source, size, factor, kind, *extra = case.split(":")
        if kind not in ("control", "candidate", "translator", "upscaler") or factor not in (
            "1",
            "2",
            "4",
        ):
            raise ValueError(case)
        benchmark(settings, source, int(size), int(extra[0]) if extra else 1, int(factor), kind)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
