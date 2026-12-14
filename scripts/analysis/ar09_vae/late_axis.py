"""Evaluate short continuation diagnostics on the canonical Axis set without changing timed VAE entries."""

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
)

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
import frequency
import vae_roundtrip as standard
from common import get_vae, write_json
from continuation import TRIALS
from fidelity import image_folder
from patch_effect import DESTINATION, FeatureRecorder
from prepare import weights_digest

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "late_phase" / "axis1000"
PILOT = DEV_DIRECTORY / "ar09_vae" / "late_smoke"
ORIGINALS = ("0130", "0131")


class Packed(standard.GroundTruthSet):
    pixels = np.load(standard.STATISTICS_DIRECTORY / "rgb.npy", mmap_mode="r")

    def load_pixels(self, names: list[str]) -> torch.Tensor:
        """Get standard CUDA RGB float [B,3,1024,1024] in [0,1] from unmodified Axis bytes."""
        batch = self.pixels[[int(name) for name in names]]
        return torch.from_numpy(batch).cuda().permute(0, 3, 1, 2).float() / 255


class Observer:
    """Pass through the exact VAE calls and collect spectra on rounded copies."""

    def __init__(self, model: torch.nn.Module, pool: ThreadPoolExecutor) -> None:
        self.vae = model
        self.pool = pool
        self.records = []
        self.original = None

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """[B,3,1024,1024] GPU RGB in [0,1] to raw [B,32,1,128,128] posterior means."""
        assert self.original is None
        self.original = images
        return self.vae.encode(images)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,1,128,128] means to unclipped [B,3,1024,1024] RGB with nominal range [0,1]."""
        assert self.original is not None
        result = self.vae.decode(codes)
        self.records.append(
            self.pool.submit(
                frequency.statistics,
                result.detach().clamp(0, 1).cpu(),
                self.original.detach().cpu(),
            )
        )
        self.original = None
        return result


@torch.no_grad()
def measure(name: str, smoke: bool) -> None:
    start = time.monotonic()
    torch.manual_seed(0)
    identity = weights_digest(name)
    model = get_vae(name).eval().requires_grad_(False)
    torch.manual_seed(0)
    root = PILOT if smoke else OUTPUT
    folder = root / name
    names = json.loads((standard.DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"]
    assert names == [f"{i:04d}" for i in range(1000)]
    if smoke:
        names = names[: standard.SMOKE_NUM_SAMPLES]
    count = len(names)
    truth = Packed(standard.DATASET_DIRECTORY / "ground_truth", names)
    assert model.encode(truth.load_pixels(names[:1])).shape == (1, 32, 1, 128, 128)
    statistics = folder / "smoke_stats" if smoke else standard.STATISTICS_DIRECTORY
    statistics.mkdir(parents=True, exist_ok=True)
    metric = standard.build_fid_evaluator(truth, statistics)
    recorder = FeatureRecorder(metric)
    destination = folder if smoke else DESTINATION
    with ThreadPoolExecutor(max_workers=1) as pool:
        observer = Observer(model, pool)
        with patch.object(standard, "build_fid_evaluator", return_value=metric) as build:
            quality, records = standard.evaluate_roundtrip(
                observer, truth, statistics, folder / "images"
            )
            build.assert_called_once_with(truth, statistics)
    assert all(map(math.isfinite, quality.values())) and len(records["psnr"]) == count
    validation = {}
    if not smoke and name in ORIGINALS:
        official = image_folder(name).parent
        control = json.loads((official / "metrics.json").read_text())["quality"]
        details = json.loads((official / "per_image.json").read_text())
        assert details["sample_names"] == names
        for key in quality:
            validation[key] = float(abs(control[key] - quality[key]))
        validation["worst_psnr"] = float(
            np.abs(np.subtract(details["psnr"], records["psnr"])).max()
        )
        print(name, "reference deviation", validation, flush=True)
        assert max(validation.values()) < 1e-5
    recorder.finish(count, destination / f"{name}.npy")
    rows = [future.result() for future in observer.records]
    assert sum(len(row) for row in rows) == count
    frequency.save(destination / f"{name}_frequency.npy", rows)
    del observer, metric, recorder
    torch.cuda.empty_cache()
    metrics = dict(
        settings=dict(
            vae=name,
            parent="0131" if name in TRIALS else name,
            weights=identity,
            dtype="torch.bfloat16",
            num_samples=count,
            sampler="posterior mean",
            hff=None,
            updates_after_two_hours=1024 if name in TRIALS else 0,
        ),
        parameters=sum(p.numel() for p in model.parameters()),
        quality=quality,
        validation=validation,
        speed=standard.measure_speed(model),
        seconds=time.monotonic() - start,
    )
    write_json(folder / "per_image.json", dict(sample_names=names, **records))
    write_json(folder / "metrics.json", metrics)
    print(name, round(metrics["seconds"], 2), quality, flush=True)


def report(names: list[str], smoke: bool) -> None:
    target = PILOT if smoke else OUTPUT
    reference = names[0]
    all_rows = []
    for name in names:
        folder = target / name
        record = json.loads((folder / "metrics.json").read_text())
        assert weights_digest(name) == record["settings"]["weights"]
        detail = json.loads((folder / "per_image.json").read_text())
        if not all_rows:
            original = detail
        assert original["sample_names"] == detail["sample_names"]
        change = np.subtract(detail["psnr"], original["psnr"])
        row = dict(
            name=name,
            **record["quality"],
            psnr_change=float(change.mean()),
            psnr_se=float(change.std(ddof=1) / math.sqrt(len(change))),
            wins=int((change > 0).sum()),
        )
        all_rows.append(row)
        print(name, *(f"{v:.6g}" for v in list(row.values())[1:]))
    write_json(
        target / ("comparison-" + "-".join(names) + ".json"),
        dict(reference=reference, rows=all_rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=(*ORIGINALS, *TRIALS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report(args.names, args.smoke)
    else:
        for name in args.names:
            measure(name, args.smoke)


if __name__ == "__main__":
    main()
