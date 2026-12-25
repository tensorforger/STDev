"""Apply variable-quality RGB export to native round trips of screened AR13 training rows."""

import argparse
import gc
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_ar13_translations import digest, freeze
from inputs import TRAIN, Native, filename
from routes import FrozenAy, Translation, initial_translator

QUALITIES = (45, 54, 62, 68, 77, 84, 90, 96)
COUNTS = {1024: 1536, 768: 1024, 512: 1024}


def export_rgb(image: np.ndarray, settings: tuple[int, int, int]) -> np.ndarray:
    """Byte HWC RGB through a JPEG grid with a specified location and quality."""
    quality, y, x = settings
    padded = cv2.copyMakeBorder(image[:, :, ::-1], y, 0, x, 0, cv2.BORDER_REFLECT_101)
    ok, encoded = cv2.imencode(".jpg", padded, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("Image export failed")
    recovered = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[y:, x:, ::-1]
    if recovered.shape != image.shape:
        raise ValueError(recovered.shape)
    return np.ascontiguousarray(recovered)


def settings(seed: int, count: int) -> list[tuple[int, int, int]]:
    """Randomize strengths while preserving half the original phase alignments."""
    rng = np.random.default_rng(seed)
    choices = []
    for _ in range(count):
        y, x = rng.integers(0, 16, 2).tolist() if rng.random() < 0.5 else (0, 0)
        choices.append((int(rng.choice(QUALITIES)), y, x))
    return choices


@torch.inference_mode()
def prepare(codec: Native, side: int, factor: int, smoke: bool) -> Path:
    """Read only the registered training subset in native mean order. Preserve its row mapping."""
    width = side // factor
    name = codec.name
    origin = filename(TRAIN, f"{name}_{side}", width)
    path = filename(TRAIN, f"{name}_compressed_{side}", width)
    count = 4 if smoke else COUNTS[side]
    data = np.load(origin, mmap_mode="r")[:count]
    if len(data) != count or data.dtype != np.float16:
        raise ValueError(origin)
    meta = json.loads(origin.with_suffix(".json").read_text())
    if meta["source"] != f"{side}_{width}.npy":
        raise ValueError(meta)
    seed = 39509 + side + factor
    table = settings(seed, count)
    record = dict(
        name=name,
        original=origin.name,
        count=count,
        seed=seed,
        qualities=list(QUALITIES),
        shape=list(data.shape),
        batch=4,
        assignments=hashlib.sha256(json.dumps(table).encode()).hexdigest(),
        inputs=hashlib.sha256(data).hexdigest(),
        rgb=meta["sha256"],
    )
    if path.is_file() and not smoke:
        info = json.loads(path.with_suffix(".json").read_text())
        if (
            any(info[key] != value for key, value in record.items())
            or digest(path) != info["digest"]
        ):
            raise FileExistsError(path)
        return path
    pending = path.with_suffix(".pending")
    if not smoke:
        result = np.lib.format.open_memmap(pending, "w+", np.float16, data.shape)
    norms = []
    with ThreadPoolExecutor(4) as workers:
        for offset in range(0, count, 4):
            piece = slice(offset, offset + 4)
            codes = torch.tensor(data[piece], device="cuda", dtype=torch.float32)
            pixels = codec.decode(codes)[:, :3].clamp(0, 1)
            raw = (pixels * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            images = np.stack(list(workers.map(export_rgb, raw, table[piece])))
            edited = torch.tensor(images, device="cuda").permute(0, 3, 1, 2).float() / 255
            means = codec.encode(edited).float()
            if means.shape != codes.shape or not means.half().isfinite().all():
                raise ValueError((origin, piece, means.shape))
            norms.extend((means - codes).square().mean((1, 2, 3)).sqrt().tolist())
            if not smoke:
                result[piece] = means.half().cpu().numpy()
    if not min(norms) > 0 or not np.isfinite(norms).all():
        raise ValueError(path)
    print(name, side, factor, count, float(np.mean(norms)), flush=True)
    if not smoke:
        result.flush()
        del result
        record.update(rms=float(np.mean(norms)), digest=digest(pending))
        path.with_suffix(".json").write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
        pending.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, choices=("h3image", "flux2", "wan21"))
    parser.add_argument("--sizes", type=int, nargs="+", choices=COUNTS, default=list(COUNTS))
    parser.add_argument("--factors", type=int, nargs="+", choices=(2, 4), default=(2, 4))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    codec = Native(args.source, training_cache=True)
    paths = [
        prepare(codec, size, factor, args.smoke) for size in args.sizes for factor in args.factors
    ]
    if args.smoke:
        return
    del codec
    gc.collect()
    torch.cuda.empty_cache()
    path = initial_translator(args.source, 1)
    translator = Translation(path)
    if translator.calls != 1:
        raise ValueError(path)
    ay = FrozenAy()
    fingerprint = digest(path)
    for item in paths:
        width = int(item.stem.rsplit("_", 1)[-1])
        count = COUNTS[int(item.stem.split("_")[-2])]
        freeze(
            translator,
            ay,
            item,
            item.with_name("repair_" + item.name),
            45241 + width,
            fingerprint,
            count,
        )


if __name__ == "__main__":
    main()
