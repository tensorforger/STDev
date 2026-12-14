"""Measure grayscale code pruning directly before adapting the VAE weights."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from grayscale import describe
from probe import vae_for
from robustness import CATEGORIES, corpus, pixels, spatial

RANKS = (2, 4, 6, 8, 12, 16, 24)
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "projection"


def read(key: str) -> tuple[dict, str]:
    path = TRAINING_DATA_DIRECTORY / ("ar10_gray" + key + "_0133") / "basis.pt"
    with path.open("rb") as f:
        signature = hashlib.file_digest(f, "sha256").hexdigest()
    assert json.loads((path.parent / "manifest.json").read_text())["sha256"] == signature
    return torch.load(path, weights_only=True, map_location="cpu"), signature


@torch.inference_mode()
def measure(smoke: bool, local: bool) -> None:
    vae, digest = vae_for("0028")
    ordinary, first = read("")
    fitted, second = read("_sensitivity")
    assert fitted["weights"] == ordinary["weights"]
    report = dict(weights=digest, ordinary=first, fitted=second, results={})
    options = ["full", "raw", "uniform", "edges"]
    if local:
        kernels, third = read("_spatial")
        assert kernels["weights"] == ordinary["weights"]
        assert kernels["calibration"] == dict(
            ar10_gray_0133=first, ar10_gray_sensitivity_0133=second
        )
        options.extend(["raw_3x3", "uniform_3x3", "edges_3x3"])
        report["spatial"] = third
    calibration, held, labels = corpus(smoke)
    target = pixels(held, "cuda")[:, 3:]
    native = np.isin(labels, CATEGORIES[:4])

    def means(alpha: torch.Tensor) -> torch.Tensor:
        """Extract grayscale means from [N,1,256,256] unit opacity as [N,32,32,32] channels last."""
        signed = alpha.mul(2).sub(1).bfloat16()
        return (
            torch.cat([vae.alpha.encode(x)[0] for x in signed.split(16)])
            .movedim(1, -1)
            .contiguous()
        )

    def decoded(z: torch.Tensor) -> torch.Tensor:
        """[N,h,w,32] raw grayscale codes to clipped [N,1,8h,8w] opacity."""
        codes = z.movedim(-1, 1).bfloat16()
        values = torch.cat([vae.alpha.decode(x) for x in codes.split(16)])
        return (values * 0.5 + 0.5).clamp(0, 1)

    base = means(target)
    stats = means(pixels(calibration, "cuda")[:, 3:])
    noise = torch.randn(
        base.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(76511)
    )
    for label in options:
        mode = label.removesuffix("_3x3")
        table = {}
        for width in (32,) if mode == "full" else ((8,) if smoke else RANKS):
            if mode == "full":
                rotation = lift = torch.eye(32, device="cuda")
            elif mode == "raw":
                rotation = ordinary[mode]["basis"][:width].cuda()
                lift = rotation.T
            else:
                config = fitted["metric"][mode]
                rotation = config["basis"][:width].cuda()
                lift = config["ranks"][str(width)]["lift"].cuda()
            kernel = kernels["ranks"][mode][str(width)]["kernel"].cuda() if label != mode else None

            def decode_narrow(z: torch.Tensor) -> torch.Tensor:
                """[N,h,w,K] projected opacity means to [N,1,8h,8w] reconstructions."""
                if kernel is None:
                    return decoded(z @ lift.T)
                plane = functional.pad(z.movedim(-1, 1), (1, 1, 1, 1), mode="replicate")
                return decoded(functional.conv2d(plane, kernel).movedim(1, -1))

            means_small = base @ rotation.T
            reference = decode_narrow(means_small)
            scales = (stats @ rotation.T).std((0, 1, 2))
            altered = decode_narrow(means_small + 0.1 * noise[..., :width] * scales)
            changes = altered[native] - reference[native]
            record = describe(target, reference, labels)
            record["jitter"] = dict(mae=float(changes.abs().mean()), spatial=spatial(changes))
            table[str(width)] = record
            print(
                label,
                width,
                *(
                    round(v, 5)
                    for v in (
                        record["native"]["mae"],
                        record["native"]["edge"],
                        record["strokes"]["thin_dice"],
                        record["aim_transparent"]["mae"],
                        record["jitter"]["mae"],
                    )
                ),
                flush=True,
            )
        report["results"][label] = table
    if not smoke:
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / "0028.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--spatial", action="store_true")
    args = parser.parse_args()
    measure(args.smoke, args.spatial)


if __name__ == "__main__":
    main()
