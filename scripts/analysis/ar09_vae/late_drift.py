"""Re-estimate channel scales and compensate latent drift after joint 0131 continuations."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from decoder_inputs import source
from decoder_pilot import gradient_profile, measure, phase_profile, summarize
from late_evaluation import FOLDER, checkpoint
from late_phase import BASE, DESTINATION, N_TEST, write_json
from linear_upscale import fit
from noise import decode


def matrix(x: torch.Tensor) -> torch.Tensor:
    """Raw [N,32,16,16] posterior means to a position-major [N×256,32] float64 matrix."""
    return x.movedim(1, -1).reshape(-1, 32).double()


@torch.inference_mode()
def run(tag: str) -> None:
    start = time.monotonic()
    record = json.loads((FOLDER / f"{tag}.json").read_text())
    model, signature = checkpoint(tag)
    assert model is not None
    model.eval().to(memory_format=torch.channels_last)
    pixels, fingerprint = source()
    old = torch.load(DESTINATION / f"{BASE}.pt", weights_only=True, map_location="cpu", mmap=True)
    assert (
        old["images"] == fingerprint
        and old["denoiser"] == record["denoiser"]
        and signature == record["checkpoint"]
    )
    x = old["means"]
    new = torch.cat([model.posterior(images)[0] for images in pixels.split(8)])
    assert x.shape == new.shape == (2048 + N_TEST, 32, 16, 16)
    old_train, old_test = x.split([2048, N_TEST])
    training, test = new.split([2048, N_TEST])
    old_scale, old_center = torch.std_mean(old_train, (0, 2, 3), correction=0, keepdim=True)
    torch.testing.assert_close(old_scale, old["scale"])
    scale, center = torch.std_mean(training, (0, 2, 3), correction=0, keepdim=True)
    w, b = fit(matrix(old_train), matrix(training))

    def remap(z: torch.Tensor) -> torch.Tensor:
        """Map [N,32,16,16] 0131 codes into the adapted raw coordinates using the training-only 1×1 fit."""
        return (matrix(z) @ w + b).float().view(len(z), 16, 16, 32).movedim(-1, 1)

    def render(z: torch.Tensor) -> torch.Tensor:
        """Decode [N,32,16,16] means to clipped [N,3,128,128] CPU RGB in [0,1]."""
        return torch.cat(
            [decode(model, y.contiguous(memory_format=torch.channels_last)) for y in z.split(8)]
        )

    generator = torch.Generator().manual_seed(920)
    white = torch.randn(test.shape, generator=generator)
    clean = render(test)
    response = render(test + white * scale * 0.10) - clean
    profile = summarize(gradient_profile(response, 8), phase_profile(response, 8))
    psnr = -10 * response.square().mean((1, 2, 3)).log10()
    original_codes = old["generated"]
    assert original_codes.shape == (640, 32, 16, 16)
    adjusted = remap(original_codes)
    rgb = render(adjusted).permute(0, 2, 3, 1).mul(255).round().byte()
    mapped = measure(rgb.numpy())
    endpoint = record["points"][-1]
    reference = float(((old_test - test) / old_scale).square().mean().sqrt())
    assert abs(reference - endpoint["code_drift"]) < 1e-4
    aligned = (old_test - old_center) / old_scale * scale + center
    residuals = [
        float(((t - test) / scale).square().mean().sqrt())
        for t in (old_test, aligned, remap(old_test))
    ]
    ratios = scale / old_scale
    result = dict(
        tag=tag,
        signature=signature,
        images=fingerprint,
        drift=residuals,
        scales=ratios.flatten().tolist(),
        g10=profile,
        noise_psnr=psnr.tolist(),
        adjusted=mapped,
        frozen=endpoint["frozen_jumps"],
        seconds=time.monotonic() - start,
    )
    write_json(FOLDER / "drift" / f"{tag}.json", result)
    print(
        tag,
        "RMS",
        *np.round(residuals, 4),
        "scale",
        float(ratios.mean()),
        "G10",
        profile["ratio"],
        "noise",
        float(psnr.mean()),
        "jumps",
        mapped["excess"],
        round(result["seconds"]),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    for name in args.names:
        run(name)


if __name__ == "__main__":
    main()
