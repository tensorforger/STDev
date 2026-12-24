"""Fit the two WiT input projections using the block choices pinned in a training plan."""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file, save_file

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.taiga.depth import sample, select_blocks
from stdev.pipelines.taiga.gains import apply_gains
from stdev.pipelines.taiga.medium_inputs import recalibrate

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
sys.path.insert(0, str(Path(__file__).parent))
from fit_gains import load, pairs
from training_path import trial
from transport_v8 import FOLDER, description

if TYPE_CHECKING:
    from interface import Plan


@torch.no_grad()
def fit(plan: "Plan") -> None:
    """Use identical noise fields and native frames before and after shortening."""
    options = plan.options
    if plan.architecture != "transport_v8" or not plan.network.get("native_skip"):
        raise ValueError("Choose a compressed two-call WiT")
    spec = options["fit_inputs"]
    parent = trial(plan.initial)
    original = load(plan.initial, plan.checkpoint)
    frames = pairs(plan.source, spec["start"], spec["count"], torch.device("cpu"))[2]
    random = torch.Generator().manual_seed(spec["seed"])
    examples = [sample(original, x, spec["size"], random) for x in frames.split(spec["batch"])]
    selection = options["keep_blocks"]
    original.predictor.blocks = original.predictor.blocks[: len(selection)]
    state = load_file(parent.output() / "checkpoints" / (plan.checkpoint + ".safetensors"))
    state = select_blocks(state, selection)
    if "block_gains" in options:
        state = apply_gains(state, options["block_gains"])
    original.load_state_dict(state)
    mapping = recalibrate(original, examples, frames, True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / (plan.name + ".safetensors")
    temp = path.with_suffix(".pending")
    save_file(dict(mapping=mapping), temp, metadata=description(plan))
    temp.replace(path)
    print(plan.name, "fitted", tuple(mapping.shape), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="+")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for number in args.numbers:
        fit(trial(number))
