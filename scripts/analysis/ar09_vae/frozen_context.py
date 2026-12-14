"""Separate remote pixel effects from remote latent effects on the same held-out originals."""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import get_vae, write_json
from frozen_curve import PAIRS, ROOT, ROWS, payload, photos, verify


def replace_border(images: torch.Tensor, width: int) -> torch.Tensor:
    """Replace the outer frame of square [N,...,H,W] images or codes with the previous sample."""
    other = images.roll(1, 0)
    other[..., width:-width, width:-width] = images[..., width:-width, width:-width]
    return other


def rms(values: torch.Tensor) -> float:
    """Pooled root mean square of floating-point errors of any shape."""
    return float(values.double().square().mean().sqrt())


def difference(values: torch.Tensor) -> dict:
    """Describe the central 128×128 of signed RGB changes in [N,3,1024,1024] byte units."""
    middle = values[..., 448:576, 448:576]
    per_image = middle.double().square().mean((1, 2, 3)).sqrt()
    return dict(
        rms=rms(middle),
        max_abs=middle.abs().max().item(),
        mean_rgb_rms=rms(middle.mean((2, 3))),
        per_image=per_image.cpu().tolist(),
    )


@torch.inference_mode()
def measure(parent: str) -> dict:
    """Decode identical codes and compare the effect of replacing an equal frame on two grids."""
    source = photos()
    rgb = source.cuda().permute(0, 3, 1, 2).float() / 255
    model = get_vae(parent).eval().requires_grad_(False)
    pixels = replace_border(rgb, 128)
    assert torch.equal(pixels[..., 128:-128, 128:-128], rgb[..., 128:-128, 128:-128])
    z, changed = [torch.cat([model.encode(x) for x in batch.split(2)]) for batch in (rgb, pixels)]
    assert z.shape == (24, 32, 1, 128, 128) and changed.shape == z.shape
    direct = replace_border(z, 16)
    code_shift = (changed - z)[..., 56:72, 56:72]
    if parent == "0133":
        assert code_shift.abs().max().item() == 0
    record = dict(
        parent=parent,
        rgb=payload(source),
        rows=ROWS,
        padding=128,
        center=128,
        code_rms=rms(code_shift),
        results={},
    )
    for name in (parent, *PAIRS[parent]):
        if name != parent:
            identity = verify(name)
            assert identity["parent"] == parent
            model = get_vae(name).eval().requires_grad_(False)
        clean, altered, other = [
            torch.cat([model.decode(x).clamp(0, 1).float() for x in batch.split(2)]) * 255
            for batch in (z, changed, direct)
        ]
        error = clean - rgb * 255
        data = dict(
            clean_rms=rms(error),
            dc_rms=rms(error.mean((2, 3))),
            pooled32_rms=rms(functional.avg_pool2d(error, 32)),
            image_border=difference(altered - clean),
            code_border=difference(other - clean),
        )
        if name != parent:
            assert data["code_border"]["max_abs"] == 0
        record["results"][name] = data
        print(
            name,
            "rms, dc, pooled32, image frame, code frame",
            *(
                round(x, 4)
                for x in (
                    data["clean_rms"],
                    data["dc_rms"],
                    data["pooled32_rms"],
                    data["image_border"]["rms"],
                    data["code_border"]["rms"],
                )
            ),
            flush=True,
        )
    write_json(ROOT / "context" / f"{parent}.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=PAIRS)
    args = parser.parse_args()
    measure(args.parent)


if __name__ == "__main__":
    main()
