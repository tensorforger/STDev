"""Score matched decoder pairs with the immutable AR12 full-image replay and sampler."""

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ar12_taiga"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "questions" / "q013_taiga_components"))
from confirm import AXIS, HOLDOUT, data_for, publish, replay, timing
from reconstruction_v1 import signature
from train import QUESTION, SOURCES, STEPS, matched_plan
from transport_v1 import renderer

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / QUESTION
DATASETS = {"axis": AXIS, "holdout": HOLDOUT}
SEED = 917
PAIRS = {
    "original": ("original", "original"),
    "translator": ("translator", "original"),
    "decoder": ("original", "decoder"),
    "joint": ("joint", "joint"),
    "translator_fast": ("translator_fast", "original"),
    "separate": ("translator", "decoder"),
    "joint_translator": ("joint", "original"),
    "joint_decoder": ("original", "joint"),
}


def assemble(source: str, pair: str) -> tuple[nn.Module, dict]:
    """Verify each raw checkpoint against the initialization before exchanging components."""
    plan = matched_plan(source, "joint")
    model = plan.build()
    original = model.state_dict()
    predictor, renderer_name = PAIRS[pair]
    states = {"original": original}
    for arm in sorted({predictor, renderer_name} - {"original"}):
        folder = matched_plan(source, arm).output()
        audit = json.loads((folder / "training.json").read_text())
        if audit["steps"] != STEPS:
            raise ValueError((source, arm, audit["steps"]))
        weights = load_file(folder / "checkpoints" / "model.safetensors")
        if weights.keys() != original.keys():
            raise ValueError((source, arm))
        for key, tensor in weights.items():
            trained = (
                key.startswith("predictor.")
                and not key.startswith("predictor.conditioning.hff_projection.")
                and arm != "decoder"
            ) or (key.startswith("rgb.") and not arm.startswith("translator"))
            if not trained and not torch.equal(tensor, original[key]):
                raise ValueError((source, arm, key))
        states[arm] = weights
    combined = {}
    for key in original:
        if key.startswith("predictor."):
            selected = predictor
        elif key.startswith("rgb."):
            selected = renderer_name
        else:
            selected = "original"
        combined[key] = states[selected][key]
    model.load_state_dict(combined, strict=True)
    info = dict(
        translator=predictor,
        decoder=renderer_name,
        translator_sha256=signature(model.predictor),
        decoder_sha256=signature(model.rgb),
        alignment_sha256=signature(model.align),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    return model, info


@torch.inference_mode()
def evaluate(source: str, pair: str, dataset: Path, seed: int) -> None:
    """Measure all 1,000 photos at 1024 square. Use eager BF16, raw weights and null HFF."""
    name = f"{source}_{pair}_{seed}"
    folder = OUTPUT / dataset.name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / (name + ".json")).exists():
        raise FileExistsError(name)
    torch.manual_seed(seed)
    start = time.monotonic()
    truth, evaluator = data_for(dataset)
    codes = torch.from_numpy(np.load(dataset / f"{source}.npy", mmap_mode="c"))
    if len(codes) != 1000 or codes.dtype != torch.float32:
        raise ValueError(source)
    model, audit = assemble(source, pair)
    decode, settings = renderer(model, matched_plan(source, "joint"))
    metadata = dict(
        name=name,
        pair=pair,
        source=source,
        dataset=dataset.name,
        count=len(codes),
        hff=None,
        precision="bfloat16",
        seed=seed,
        weights="raw",
        effort="high",
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        codes_sha256=hashlib.sha256(codes.numpy()).hexdigest(),
        **audit,
        **settings,
    )
    metadata.update(timing(decode, codes, False))
    examples = None
    if dataset == AXIS:
        examples = folder / "examples" / name
        examples.mkdir(parents=True, exist_ok=True)
    scores, arrays = replay(decode, truth, codes, evaluator, seed, examples=examples, fidelity=True)
    metadata.update(
        seconds=time.monotonic() - start,
        final_rng=hashlib.sha256(torch.cuda.get_rng_state().numpy()).hexdigest(),
    )
    publish(folder, name, arrays, metadata | scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("tasks", nargs="+", help="Dataset and pair separated by a slash")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--latest-start", type=int, help="Optional latest Unix start time")
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    for task in arguments.tasks:
        group, name = task.split("/")
        if arguments.latest_start is not None and time.time() >= arguments.latest_start:
            print("Budget reached before", task, flush=True)
            return
        print("Starting", arguments.source, task, flush=True)
        evaluate(arguments.source, name, DATASETS[group], arguments.seed)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
