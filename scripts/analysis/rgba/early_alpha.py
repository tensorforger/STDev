"""Inspect a fixed small subset of the alpha-only matched checkpoint before the full benchmark."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from grayscale import describe
from probe import PHASE
from robustness import CATEGORIES, corpus, pixels

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "early_alpha"


@torch.inference_mode()
def measure(name: str, checkpoint: str) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    assert config.SPLIT and config.ENCODER_FLOW == config.DECODER_FLOW == "none"
    weights = experiment.directory() / "checkpoints" / (checkpoint + ".pt")
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / f"{name}-{checkpoint}.json"
    if file.exists():
        record = json.loads(file.read_text())
        assert record["weights"] == digest
        return
    model = experiment.load(checkpoint=checkpoint + ".pt", device="cpu", dtype=torch.float32)
    _, held, groups = corpus(False)
    ids = np.concatenate([np.flatnonzero(groups == key)[:6] for key in CATEGORIES])
    truth = pixels(held[ids], "cpu")[:, 3:]
    parts = []
    for batch in truth.split(3):
        if hasattr(model.alpha, "encode") and hasattr(model.alpha, "decode"):
            raw = model.alpha.encode(batch * 2 - 1)[0]
            parts.append(model.alpha.decode(raw) * 0.5 + 0.5)
        else:
            inputs = batch.expand(-1, 4, -1, -1).contiguous(memory_format=torch.channels_last)
            parts.append(model.decode(model.encode(inputs))[:, 3:])
    result = torch.cat(parts)
    record = describe(truth, result, groups[ids])
    record.update(
        weights=digest,
        ids=ids.tolist(),
        name=name,
        checkpoint=checkpoint,
        dtype="float32",
        sampler="mean",
    )
    file.write_text(json.dumps(record, allow_nan=False, indent=2))
    print(
        name,
        checkpoint,
        *(
            round(item, 6)
            for item in (
                record["native"]["mae"],
                record["native"]["edge"],
                record["strokes"]["thin_dice"],
                record["aim_transparent"]["mae"],
                record["photo"]["mae"],
            )
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--checkpoint", choices=("matched", "model"), default="matched")
    args = parser.parse_args()
    torch.set_num_threads(9)
    for name in args.names:
        measure(name, args.checkpoint)


if __name__ == "__main__":
    main()
