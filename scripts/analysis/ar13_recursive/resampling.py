"""Change exactly one random draw in the published chain on each untouched generated latent."""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment import (
    COMMIT,
    OUTPUT,
    RELEASE,
    PublicPipe,
    TranslateSettings,
    UpscaleSettings,
    public,
    write,
)
from stability import CACHE, SOURCE, residual, summarize, to_byte

DIFFERENCE = 73000


def effects(original: Tensor, changed: Tensor, factor: int) -> dict:
    """BCHW byte RGB at final resolution. Report RMS changes in levels for one scene."""
    if original.shape != changed.shape or original.shape != (1, 3, 1024 * factor, 1024 * factor):
        raise ValueError((original.shape, changed.shape))
    delta = changed.float() - original.float()
    aligned = functional.avg_pool2d(delta, factor)
    offsets = functional.avg_pool2d(aligned, 16)
    patch = functional.avg_pool2d(aligned.square(), 32).mean(1).sqrt()
    return dict(
        output=residual(delta).item(),
        input_scale=residual(aligned).item(),
        coarse=residual(offsets).item(),
        patch_p99=patch.quantile(0.99).item(),
        patch_max=patch.max().item(),
    )


def enlarge(pipe: PublicPipe, raw: Tensor, index: int) -> Tensor:
    """CPU BCHW input codes to one 2× CPU BCHW prediction with ordinary node settings."""
    return pipe.upscaler.upscale(raw, UpscaleSettings(seed=index, hff=-1.0, guidance=1.0))


def decode(pipe: PublicPipe, codes: Tensor) -> Tensor:
    """CPU BCHW latent to finite byte BCHW RGB on CUDA, with the default public decoder."""
    values = pipe.decode(codes)
    if not values.isfinite().all():
        raise FloatingPointError("Nonfinite decoder output")
    return to_byte(values)


@torch.inference_mode()
def scene(pipe: PublicPipe, data: Tensor, seed: int, verify: bool) -> dict:
    """Hold the CPU BCHW source fixed. Only one stochastic stage changes in each replay."""
    code = (
        data
        if pipe.translator is None
        else pipe.translator.translate(data, TranslateSettings(seed=917))
    )
    first = enlarge(pipe, code, seed)
    last = first if pipe.factor == 2 else enlarge(pipe, first, seed + 100000)
    if verify:
        torch.testing.assert_close(last, pipe.latents(data, seed), atol=0, rtol=0)
    baseline = decode(pipe, last)
    changes = {}

    def finish(prediction: Tensor) -> dict:
        """Complete an alternative first step in CPU BCHW, keeping the next noise draw identical."""
        if pipe.factor == 4:
            prediction = enlarge(pipe, prediction, seed + 100000)
        return effects(baseline, decode(pipe, prediction), pipe.factor)

    if pipe.translator is not None:
        test = pipe.translator.translate(data, TranslateSettings(seed=917 + DIFFERENCE))
        changes["translation"] = finish(enlarge(pipe, test, seed))
    changes["first"] = finish(enlarge(pipe, code, seed + DIFFERENCE))
    if pipe.factor == 4:
        alternative = enlarge(pipe, first, seed + 100000 + DIFFERENCE)
        changes["second"] = effects(baseline, decode(pipe, alternative), pipe.factor)
    return changes


def check(spec: str, args: argparse.Namespace) -> None:
    source, size, factor, kind, *extra = spec.split(":")
    if (
        source not in SOURCE
        or kind not in ("control", "candidate", "native", "translator", "upscaler")
        or factor not in ("2", "4")
    ):
        raise ValueError(spec)
    root = CACHE / source
    entries = json.loads((root / "manifest.json").read_text())["scenes"]
    if len(entries) != 16:
        raise ValueError(root)
    pipe = PublicPipe(
        source, int(size), int(extra[0]) if extra else 1, int(factor), kind, args.release
    )
    folder = OUTPUT / "resampling" / args.label
    if args.smoke:
        entries = entries[:1]
        folder = folder / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (spec.replace(":", "_") + ".json")
    identity = dict(runtime=COMMIT, files=pipe.files, spec=spec, delta=DIFFERENCE, scenes=entries)
    if dest.exists():
        if json.loads(dest.read_text())["identity"] != identity:
            raise ValueError(dest)
        return
    records = []
    for i, entry in enumerate(entries):
        batch = load_file(root / (entry["key"] + ".safetensors"))
        codes = public(source, batch["original"])
        records.append(scene(pipe, codes, entry["seed"], not i))
    scores = {name: summarize([row[name] for row in records]) for name in records[0]}
    write(dest, dict(identity=identity, scores=scores, values=records))
    print(spec, {k: round(v["input_scale"][1], 3) for k, v in scores.items()}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, nargs="+", help="source:size:scale:kind[:calls]")
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for spec in args.cases:
        check(spec, args)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
