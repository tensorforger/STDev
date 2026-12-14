"""Separate changes in global RGB offsets from spatial errors at the scratch training checkpoints."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
from latent_curve import OUTPUT, center, load_run, training_images, write_json

FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "crop_bias"


def components(error: torch.Tensor) -> dict:
    """Decompose [16,3,256,256] signed RGB errors on [-1,1] into patch means and residuals."""
    offset = error.mean((2, 3), keepdim=True)
    constant = offset.mean(0, keepdim=True)
    original = error.square().mean((1, 2, 3))
    after = (error - constant).square().mean((1, 2, 3))
    within = (error - offset).square().mean((1, 2, 3))
    torch.testing.assert_close(
        original, within + offset.square().mean((1, 2, 3)), atol=1e-8, rtol=1e-5
    )
    torch.testing.assert_close(
        original.mean(), after.mean() + constant.square().mean(), atol=1e-8, rtol=1e-5
    )
    return dict(
        raw=float((-10 * original.log10()).mean()),
        common=float((-10 * after.log10()).mean()),
        centered=float((-10 * within.log10()).mean()),
        mean_squared_share=float(constant.square().mean() / original.mean()),
        color=(constant * 255).flatten().tolist(),
    )


@torch.inference_mode()
def measure(names: list[str], minutes: list[int]) -> None:
    assert not torch.cuda.is_available()
    images = center(training_images(), 256)
    print(
        "model minute PSNR minus_common_offset minus_croplevel_offset shared_fraction RGB_byte_offset"
    )
    for name in names:
        run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
        for minute in minutes:
            root = research_run_directory("ar09_vae", f"run_{name}") / "checkpoints"
            weights = root / ("model.pt" if minute == 120 else f"minute_{minute:02d}.pt")
            reference = json.loads((OUTPUT / name / f"{minute:03d}.json").read_text())
            with weights.open("rb") as file:
                assert reference["weights"] == hashlib.file_digest(file, "sha256").hexdigest()
            path = FOLDER / name / f"{minute:03d}.json"
            if path.exists():
                result = json.loads(path.read_text())
                assert result["weights"] == reference["weights"]
            else:
                model = run.build()
                model.load_state_dict(
                    torch.load(weights, mmap=True, map_location="cpu", weights_only=True),
                    assign=True,
                )
                model.eval().to(memory_format=torch.channels_last)
                decoded = torch.cat(
                    [model.reconstruct(model.posterior(batch)[0]) for batch in images.split(4)]
                )
                error = (decoded * 0.5 + 0.5).clamp(0, 1) - (images * 0.5 + 0.5)
                result = components(error)
                assert abs(result["raw"] - reference["psnr"]) < 1e-4
                result.update(weights=reference["weights"], photos=reference["photos"])
                write_json(path, result)
            print(
                name,
                minute,
                *[
                    round(x, 4)
                    for x in [
                        *(result[k] for k in ("raw", "common", "centered", "mean_squared_share")),
                        *result["color"],
                    ]
                ],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--minutes", default=[30, 60, 90, 120], type=int, nargs="+")
    args = parser.parse_args()
    measure(args.models, args.minutes)
