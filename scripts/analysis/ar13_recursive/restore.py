"""Restore released Steppe translators and upscalers using the training team's R2 manifests."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, TRAINING_RUNS_DIRECTORY
from stdev.storage.checkpoints import download_checkpoint

UPSCALERS = ("ayvae_rf_v1", "ayvae_dmd_100_double_v1", "ayvae_dmd_20_double_v1", "ayvae_edge_v1")


def restore(run: str, expected: str | None) -> dict:
    path = TRAINING_RUNS_DIRECTORY / run / "final.safetensors"
    download_checkpoint(run, path.name, path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected and digest != expected:
        raise ValueError((run, digest))
    print(run, path.stat().st_size, digest[:12], flush=True)
    return dict(run=run, size=path.stat().st_size, sha256=digest)


def main() -> None:
    manifest = REPOSITORY_ROOT / "reports/ayvae/translator_checkpoints.csv"
    with manifest.open() as stream:
        items = {
            Path(r["r2"]).parent.name: r["sha256"]
            for r in csv.DictReader(stream)
            if r["weights"] == "ema"
        }
    if len(items) != 22:
        raise ValueError(len(items))
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
    folder.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        results = [pool.submit(restore, key, None) for key in UPSCALERS]
        results.extend(pool.submit(restore, key, sha) for key, sha in items.items())
        values = [f.result() for f in results]
    (folder / "initial.json").write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    main()
