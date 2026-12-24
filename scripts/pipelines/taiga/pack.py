"""Export portable BF16 Taiga decoders from checkpoints trained on normalized native means."""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY
from stdev.vaes.taiga import FORMAT, TaigaDecoder

sys.path.insert(0, str(Path(__file__).parent))
from adapt import RECIPE, digest, restore
from initialize import architecture


def describe(checkpoint: Path) -> dict:
    """Read architecture and provenance without embedding local data paths."""
    with safe_open(checkpoint, framework="pt") as package:
        meta = package.metadata() or {}
    plan = json.loads(meta.get("taiga.plan", "{}"))
    if plan.get("format") != RECIPE:
        raise ValueError("Supply a trained portable adaptation checkpoint")
    if not re.fullmatch("[A-Za-z0-9_]+", plan["name"]) or not re.fullmatch(
        r"model|ema|minute_[0-9]{4,}(?:_ema)?", meta["taiga.weights"]
    ):
        raise ValueError("Unexpected adaptation name or checkpoint")
    return dict(
        input="normalized",
        space=plan["space"],
        source=plan["space"]["name"],
        effort=plan["effort"],
        architecture=architecture(plan),
        network=plan["network"],
        precision="bfloat16",
        run=plan["name"],
        checkpoint=meta["taiga.weights"],
        steps=int(meta["taiga.steps"]),
        checkpoint_sha256=digest(checkpoint),
        initial_sha256=plan["initial_sha256"],
        manifest_sha256=plan["manifest_sha256"],
        objective="velocity" if plan["options"].get("velocity") else "image",
    )


@torch.inference_mode()
def validate(checkpoint: Path, path: Path) -> dict:
    """Compare the portable inference path to the BF16-rounded training network in FP32."""
    decoder = TaigaDecoder(path, device="cpu", dtype=torch.float32)
    model = restore(checkpoint).eval().requires_grad_(False)
    model.to(dtype=torch.bfloat16, memory_format=torch.channels_last).float()
    stride = decoder.stride
    torch.manual_seed(271)
    codes = torch.randn(1, decoder.channels, 144 // stride, 208 // stride)
    if decoder.metadata["architecture"] != "direct":
        noise = torch.randn(1, 32, 18, 26) * model.noise
        expected = model.decode(codes, noise=noise)
        actual = decoder.decode(codes.unsqueeze(2), noise=noise)
        tiled = decoder.decode(codes, core=128, noise=noise, offload_tokens=True)
    else:
        expected = model.decode(codes)
        actual = decoder(codes.unsqueeze(2))
        tiled = decoder.decode(codes, core=128)
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual, tiled, atol=5e-5, rtol=5e-5)
    try:
        decoder.normalize(codes)
    except ValueError:
        pass
    else:
        raise AssertionError("A portable package must not normalize inputs twice")
    return dict(
        export_max_error=(expected - actual).abs().max().item(),
        tile_max_error=(actual - tiled).abs().max().item(),
    )


def export(checkpoint: Path, trial: bool) -> dict:
    """Keep portable trial files separate from trained exports and refuse mismatched replacements."""
    spec = describe(checkpoint)
    root = (
        ANALYSIS_OUTPUTS_DIRECTORY / "taiga" / "packages"
        if trial
        else EXPORTS_DIRECTORY / "taiga_adapt"
    )
    root.mkdir(exist_ok=True, parents=True)
    name = f"{spec['run']}_{spec['checkpoint']}_bf16.safetensors"
    target = root / name
    weights = load_file(checkpoint)
    if not all(tensor.isfinite().all() for tensor in weights.values()):
        raise ValueError("Non-finite FP32 adaptation")
    rounded = {
        k: v.bfloat16().contiguous() if v.is_floating_point() else v.contiguous()
        for k, v in weights.items()
    }
    del weights
    if not all(tensor.isfinite().all() for tensor in rounded.values()):
        raise ValueError("Non-finite BF16 adaptation")
    metadata = dict(format=FORMAT, taiga=json.dumps(spec, sort_keys=True, separators=(",", ":")))
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        temporary = Path(scratch) / name
        save_file(rounded, temporary, metadata=metadata)
        del rounded
        comparison = validate(checkpoint, temporary)
        try:
            os.link(temporary, target)
        except FileExistsError:
            with safe_open(target, framework="pt") as existing:
                if existing.metadata() != metadata:
                    raise
            before, after = load_file(target), load_file(temporary)
            if before.keys() != after.keys() or not all(
                torch.equal(before[k], v) for k, v in after.items()
            ):
                raise
    return dict(
        file=str(target), sha256=digest(target), bytes=target.stat().st_size, **spec, **comparison
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    for file in args.checkpoints:
        print(json.dumps(export(file, args.trial), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
