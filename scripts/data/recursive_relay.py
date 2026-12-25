"""Simulate a second upscale after an RGB export, native re-encode and fresh translation."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_ar13_translations import digest, freeze
from inputs import AXIS, HOLDOUT, TRAIN, Native, filename
from routes import FrozenAy, Translation, Upscale, initial_translator, initial_upscaler

ROOTS = {"train": TRAIN, "axis": AXIS, "holdout": HOLDOUT}


def enlarge(
    codes: Tensor,
    translator: Translation,
    upscaler: Upscale,
    decoder: FrozenAy,
    generator: torch.Generator,
    side: int,
) -> Tensor:
    """Quarter-resolution BCHW native means to RGB [B,3,side/2,side/2] in [0,1] after byte export."""
    shape = side // 32
    kwargs = {"device": codes.device, "generator": generator}
    with torch.autocast("cuda", torch.bfloat16):
        noise = torch.randn(len(codes), 32, shape, shape, **kwargs)
        translated = decoder.complete(translator(codes, noise))
        noise = torch.randn(len(codes), 48, shape * 2, shape * 2, **kwargs)
        enlarged = upscaler(translated, noise)
    pixels = decoder(enlarged).float().clamp(-1, 1)
    return (127.5 * (pixels + 1)).round() / 255


@torch.inference_mode()
def relay(
    source: str,
    root: Path,
    side: int,
    count: int,
    batch: int,
    codec: Native,
    translator: Translation,
    upscaler: Upscale,
    decoder: FrozenAy,
    seed: int,
    smoke: bool,
) -> Path:
    """Keep separate native caches for training and each diagnostic split."""
    training = root == TRAIN
    if root not in ROOTS.values() or (not training and (side not in (512, 1024) or count != 1000)):
        raise ValueError(root)
    stem = f"{source}_{side}" if training else source
    original = filename(root, stem, side // 4)
    destination = (
        filename(root, "relay_" + stem, side // 2)
        if training
        else filename(root, stem, side // 2, "_relay")
    )
    codes = np.load(original, mmap_mode="r")[:count]
    if count != len(codes):
        raise ValueError(original)
    config = dict(
        count=count,
        seed=seed,
        original=original.name,
        inputs=hashlib.sha256(codes).hexdigest(),
        translator=digest(translator.path),
        upscaler=digest(upscaler.path),
        batch=batch,
    )
    if destination.exists() and not smoke:
        info = json.loads(destination.with_suffix(".json").read_text())
        if any(value != info[k] for k, value in config.items()):
            raise FileExistsError(destination)
        return destination
    reference = np.load(filename(root, stem, side // 2), mmap_mode="r")[:count]
    pending = destination.with_suffix(".pending")
    if not smoke:
        values = np.lib.format.open_memmap(pending, "w+", np.float16, reference.shape)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    errors = []
    start = time.monotonic()
    for i in range(0, count, batch):
        section = slice(i, i + batch)
        means = torch.tensor(codes[section], device="cuda", dtype=torch.float32)
        pixels = enlarge(means, translator, upscaler, decoder, rng, side)
        output = codec.encode(pixels).half().cpu().numpy()
        if output.shape != reference[section].shape or not np.isfinite(output).all():
            raise ValueError((i, output.shape, reference[section].shape))
        errors.append(
            np.mean((output.astype(np.float32) - reference[section]) ** 2, axis=(1, 2, 3))
        )
        if smoke:
            break
        values[section] = output
    info = dict(
        **config,
        seconds=time.monotonic() - start,
        latent_rms=float(np.mean(np.sqrt(np.concatenate(errors)))),
    )
    print(destination, info, flush=True)
    if not smoke:
        values.flush()
        destination.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        pending.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources", nargs="+", choices=("h3image", "flux2", "wan21"), required=True
    )
    parser.add_argument("--split", choices=ROOTS, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Also cache the stock second translation on training rows",
    )
    parser.add_argument(
        "--test-sides",
        type=int,
        nargs="+",
        choices=(256, 512),
        help="Native width after export and re-encoding, before the diagnostic chain",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = ROOTS[args.split]
    train = root == TRAIN
    if args.test_sides and train:
        raise ValueError("Evaluation widths apply only to the reserved splits")
    sides = (1024, 768, 512) if train else tuple(2 * s for s in args.test_sides or [512])
    if args.freeze and not train:
        raise ValueError("The evaluation translator is always loaded by evaluate.py")
    upscaler = Upscale(initial_upscaler(20 if train else 100))
    decoder = FrozenAy()
    for source in args.sources:
        codec = Native(source, training_cache=train)
        translator = Translation(initial_translator(source, 1))
        for side in sides:
            count = (args.limit if side == 1024 else args.limit // 2) if train else 1000
            seed = {"train": 48529, "axis": 87539, "holdout": 92291}[args.split] + side
            path = relay(
                source,
                root,
                side,
                count,
                args.batch,
                codec,
                translator,
                upscaler,
                decoder,
                seed,
                args.smoke,
            )
            if args.freeze and not args.smoke:
                freeze(
                    translator,
                    decoder,
                    path,
                    root / ("stock_" + path.name),
                    31317 + side // 2,
                    digest(translator.path),
                    count,
                )
        del translator, codec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
