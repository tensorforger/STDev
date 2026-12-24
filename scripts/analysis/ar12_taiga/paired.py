"""Image-level paired patch FID sensitivity for confirmed decoders using AR11's estimator."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ar11_ayvae"))
from paired_fid import Distribution, score

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "confirmation"
DATASETS = {"axis": "axis_v1_1k_taiga", "holdout": "taiga_holdout_4klsdb_1k"}


def estimate(folder: Path, name: str, real: Distribution, ridge: float) -> None:
    metadata = json.loads((folder / (name + ".json")).read_text())
    if (
        metadata["dataset"] != folder.name
        or metadata["count"] != 1000
        or metadata["hff"] is not None
    ):
        raise ValueError(name)
    features = load_file(folder / (name + ".safetensors"))
    value, influence = score(real, Distribution.from_samples(features["features"]), ridge)
    if (
        abs(value - metadata["patch_fid"]) >= 0.001
        or abs(features["psnr"].mean() - metadata["psnr"]) >= 0.001
    ):
        raise ValueError(f"Replay {name} scored {value} vs {metadata['patch_fid']}")
    output = folder / "influence"
    output.mkdir(exist_ok=True)
    staging = output / (name + ".pending")
    save_file(
        dict(
            influence=influence,
            psnr=features["psnr"],
            patch_fid=np.asarray([value]),
            ridge=np.asarray([ridge]),
        ),
        staging,
    )
    staging.replace(output / (name + ".safetensors"))


def compare(folder: Path, first: str, second: str) -> dict:
    a, b = [load_file(folder / "influence" / (key + ".safetensors")) for key in (first, second)]
    if not np.array_equal(a["ridge"], b["ridge"]):
        raise ValueError("Use the same regularization for all scores")
    difference = b["influence"] - a["influence"]
    psnr = b["psnr"] - a["psnr"]
    return dict(
        dataset=folder.name,
        first=first,
        second=second,
        patch_fid_difference=float(b["patch_fid"][0] - a["patch_fid"][0]),
        patch_fid_local_se=float(difference.std(ddof=1) / math.sqrt(len(psnr))),
        psnr_difference=float(psnr.mean()),
        psnr_se=float(psnr.std(ddof=1) / math.sqrt(len(psnr))),
        psnr_improved_fraction=float((psnr > 0).mean()),
        images=len(psnr),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="axis")
    parser.add_argument("--ridge", type=float, default=0.0)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    folder = ROOT / DATASETS[args.dataset]
    if not args.reuse:
        real = Distribution.from_samples(load_file(folder / "real.safetensors")["features"])
        for name in args.names:
            estimate(folder, name, real, args.ridge)
    for other in args.names[1:]:
        item = compare(folder, args.names[0], other)
        path = folder / "influence" / f"{args.names[0]}_to_{other}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(item, indent=2) + "\n")
        temporary.replace(path)
        print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
