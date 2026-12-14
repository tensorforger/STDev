"""Validate ancillary pilot records against saved state dictionaries and replay the noise schedule."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from late_alignment import BATCH, INPUTS, STEPS
from late_evaluation import FOLDER, checkpoint
from late_phase import PhaseTrial, write_json


@torch.inference_mode()
def verify(tag: str, cache: dict) -> dict:
    """Check the pilot training identities and remeasure validation outputs from the stored weights."""
    model, digest = checkpoint(tag)
    assert model is not None
    record = json.loads((FOLDER / f"{tag}.json").read_text())
    mode, dose, seed, *suffix = tag.split("_")
    texture = "texture" in suffix
    relative = "relative" in suffix
    assert record.get("relative", False) == relative
    assert record["checkpoint"] == digest and record["samples"] == cache["signature"]
    assert (
        mode == record["mode"] and int(seed) == record["seed"] and int(dose) == record["strength"]
    )
    assert record["texture"] == (2.4 if texture else 0.6)
    trial = PhaseTrial(int(dose), int(seed), texture, relative)
    assert trial.scale == record["coefficient"] and trial.data["denoiser"] == record["denoiser"]
    for _ in range(STEPS):
        draw = torch.randn((BATCH, 32, 16, 16), generator=trial.generator)
        trial.digest.update(draw.numpy())
    assert trial.digest.hexdigest() == record["noise"]
    order = np.random.default_rng(int(seed) + 5300).permutation(STEPS)
    assert hashlib.sha256(order.tobytes()).hexdigest() == record["order"]
    end = record["points"][-1]
    assert end["step"] == STEPS
    model.to(memory_format=torch.channels_last)
    evaluated = trial.evaluate(model, cache)
    values = {}
    for key in ("check_psnr", "response_psnr", "code_drift"):
        values[key] = abs(evaluated[key] - end[key])
        assert values[key] < 1e-4
    for key in ("ratio", "max_min", "phases", "per_image_energy"):
        np.testing.assert_allclose(
            evaluated["profile"][key], end["profile"][key], atol=1e-5, rtol=1e-4
        )
    for k, data in evaluated["gratings"].items():
        np.testing.assert_allclose(data, end["gratings"][k], atol=0.0002, rtol=0.0001)
    values["frozen_jumps"] = abs(
        evaluated["frozen_jumps"]["excess"] - end["frozen_jumps"]["excess"]
    )
    assert values["frozen_jumps"] < 0.00005
    print(tag, digest[:12], values, flush=True)
    return dict(tag=tag, checkpoint=digest, errors=values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    cache = torch.load(INPUTS, map_location="cpu", weights_only=True, mmap=True)
    for tag in args.tags:
        write_json(FOLDER / "validation" / f"{tag}.json", verify(tag, cache))


if __name__ == "__main__":
    main()
