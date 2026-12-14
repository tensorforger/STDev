"""Fit the AR10 opacity projection on the selected frozen RGB encoder with a CPU pass."""

import argparse
import sys

import torch

from stdev.paths import REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY
from stdev.pipelines.vae.layers import (
    TRAIN_PIXELS,
    calibrated_basis,
    calibration_directory,
    check_layers,
)
from stdev.pipelines.vae.model import digest, verify_file
from stdev.pipelines.vae.selection import rgb_model, selection, write_json

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
from calibrate_ar10_gray import sources, spectrum


@torch.inference_mode()
def fit(parent: dict) -> None:
    folder = calibration_directory(parent)
    folder.mkdir(exist_ok=True, parents=True)
    model = rgb_model(parent).to(memory_format=torch.channels_last)
    alpha, manifest = sources()
    if manifest["alpha"] != "c8466f514eee027abff9c9ac12cd809a1932067fcd4ca5cb75f212a5ff7e85e0":
        raise ValueError("Different opacity controls or subject draw")
    points = []
    for index, batch in enumerate(alpha.split(4)):
        image = (
            (batch.float() / 127.5 - 1)
            .expand(-1, 3, -1, -1)
            .contiguous(memory_format=torch.channels_last)
        )
        mean, log_variance = model.posterior(image)
        points.append(torch.cat((mean, log_variance), 1).permute(0, 2, 3, 1).reshape(-1, 64))
        if (index + 1) % 26 == 0:
            print("Projected", 4 * (index + 1), "planes", flush=True)
    values = torch.cat(points).double()
    if len(values) != 425984 or not values.isfinite().all():
        raise ValueError("Invalid grayscale calibration cells")
    means, log_variances = values.chunk(2, dim=1)
    raw = spectrum(means.T @ means / len(means))
    squared = raw["basis"].double().square()
    raw["bias_correction"] = (
        ((log_variances.exp() @ squared.T).log() - log_variances @ squared.T).mean(0).float()
    )
    path = folder / "basis.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(dict(raw=raw, weights=parent["sha256"]), temporary)
    temporary.replace(path)
    manifest.update(
        weights=parent["sha256"],
        pixels=TRAIN_PIXELS,
        sha256=digest(path),
        count=len(alpha),
        cells=len(means),
        average_kl=float((0.5 * (means.square() + log_variances.exp() - log_variances - 1)).mean()),
    )
    write_json(folder / "manifest.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-run", required=True)
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    parent = selection(args.rgb_run)
    check_layers()
    if not (calibration_directory(parent) / "manifest.json").exists():
        fit(parent)
    raw, checksum = calibrated_basis(parent)
    print("basis", checksum, "fraction retained at 16", float(raw["fraction"][15]), flush=True)
    if args.rgb_run == "0133":
        path = TRAINING_DATA_DIRECTORY / "ar10_gray_0133" / "basis.pt"
        verify_file(path, "b598a5cefa95feb863435a9a914f7212f2fdee380757c160605920262c3cc48b")
        archived = torch.load(path, weights_only=True, map_location="cpu")["raw"]
        for name, old in archived.items():
            error = (old - raw[name]).abs().max()
            print(name, "max absolute error", float(error), flush=True)
            torch.testing.assert_close(raw[name], old)


if __name__ == "__main__":
    main()
