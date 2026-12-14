"""Intervene on KVAE GroupNorm statistics and attention keys/values for matched border swaps."""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch import nn

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import write_json
from frozen_context import replace_border, rms
from frozen_curve import ROOT, ROWS, TEMPORARY, decoder, payload, photos
from noise import model_for
from prepare import weights_digest

NAMES = ("original", "changed", "hold_norm", "hold_kv", "hold_both")
INDICES = list(range(0, len(ROWS), 2))
FOLDER = ROOT / "normalization"


def paired_norm(
    module: nn.GroupNorm, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
) -> torch.Tensor:
    """Hold statistics in rows 2 and 4 of a [5,C,H,W] features batch to those of row zero."""
    x = inputs[0]
    n, c, h, w = x.shape
    assert n == 5 and x.dtype == torch.float32 and c % module.num_groups == 0
    _, mu, inv = torch.native_group_norm(
        x[:1], module.weight, module.bias, 1, c, h * w, module.num_groups, module.eps
    )
    scale = inv.repeat_interleave(c // module.num_groups, dim=1) * module.weight[None]
    shift = module.bias[None] - mu.repeat_interleave(c // module.num_groups, dim=1) * scale
    part = x[2::2]
    output[2::2] = torch.addcmul(shift[..., None, None], part, scale[..., None, None])
    return output


def paired_keys(
    module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
) -> torch.Tensor:
    """Hold K or V constant in rows 3 and 4 of projected [5,C,h,w] attention features."""
    assert len(output) == 5
    output[3:] = output[0:1].clone()
    return output


@torch.inference_mode()
def prepare(check: bool) -> None:
    start = time.monotonic()
    rgb = photos()
    signature = payload(rgb)
    cache = torch.load(TEMPORARY / "kvae.pt", weights_only=True, map_location="cpu", mmap=True)
    assert cache["rgb"] == signature and weights_digest("kvae") == cache["weights"]
    changed = replace_border(rgb.permute(0, 3, 1, 2), 128)
    source = rgb.permute(0, 3, 1, 2)
    model = model_for("kvae", "cpu").model.encoder
    norms = [m for m in model.modules() if isinstance(m, nn.GroupNorm)]
    assert len(norms) == 22
    for layer in norms:
        layer.register_forward_hook(paired_norm)
    attention = model.mid.attn_1
    for projection in [attention.k, attention.v]:
        projection.register_forward_hook(paired_keys)
    for i in INDICES:
        path = TEMPORARY / f"context_{i:02d}.pt"
        if path.exists():
            old = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            assert (
                old["rgb"] == signature and old["weights"] == cache["weights"] and old["index"] == i
            )
            continue
        batch = (
            torch.stack([source[i], *[changed[i]] * 4])
            .float()
            .contiguous(memory_format=torch.channels_last)
        )
        codes = model(batch.div(255).mul(2).sub(1)).chunk(2, dim=1)[0].contiguous()
        assert codes.shape == (5, 32, 128, 128) and codes.isfinite().all()
        delta = codes[..., 56:72, 56:72] - codes[0:1, ..., 56:72, 56:72]
        reference = rms(codes[0] - cache["codes"][i])
        values = [rms(item) for item in delta]
        print(
            i,
            "replay",
            reference,
            "central code shifts",
            values,
            "seconds",
            round(time.monotonic() - start),
            flush=True,
        )
        assert reference < 1e-3 and values[4] < 1e-3 and values[1] > 1e-3
        temporary = path.with_suffix(".tmp")
        torch.save(
            dict(index=i, rgb=signature, weights=cache["weights"], codes=codes, replay=reference),
            temporary,
        )
        temporary.replace(path)
        if check:
            break


@torch.inference_mode()
def analyze(name: str, device: str) -> None:
    signature = weights_digest("kvae")
    archive = [
        torch.load(
            TEMPORARY / f"context_{i:02d}.pt", weights_only=True, map_location="cpu", mmap=True
        )
        for i in INDICES
    ]
    assert all(
        x["weights"] == signature and x["index"] == i for i, x in zip(INDICES, archive, strict=True)
    )
    assert len({x["rgb"] for x in archive}) == 1
    if name != "encoder":
        student = decoder(name, 30).to(device=device, memory_format=torch.channels_last)
    rows = []
    for record in archive:
        z = record["codes"]
        if name == "encoder":
            center = z[..., 56:72, 56:72]
        else:
            crop = z[..., 8:120, 8:120].contiguous(memory_format=torch.channels_last)
            center = (
                student(crop.to(device))[..., 384:512, 384:512].float().add(1).mul(0.5).clamp(0, 1)
                * 255
            )
        delta = center - center[0:1]
        rows.append([rms(x) for x in delta])
    summary = dict(zip(NAMES, torch.tensor(rows).square().mean(0).sqrt().tolist(), strict=True))
    result = dict(
        name=name,
        indices=INDICES,
        rows=[ROWS[i] for i in INDICES],
        weights=signature,
        measurement="raw codes" if name == "encoder" else "RGB byte levels",
        rms=summary,
        per_image=rows,
        replay=max(x["replay"] for x in archive),
    )
    if name != "encoder":
        result["decoder"] = weights_digest(name)
    write_json(FOLDER / f"{name}.json", result)
    print(name, summary, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("prepare", "encoder", "0140", "0142"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.name == "prepare":
        prepare(args.check)
    else:
        analyze(args.name, args.device)


if __name__ == "__main__":
    main()
