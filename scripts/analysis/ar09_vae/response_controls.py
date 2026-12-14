"""Identify the starting weights, trainable blocks and exact codes used in round 37."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    research_run_directory,
)

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import write_json
from frozen_curve import read

BASE = "0133"
START = "0141"
TRIALS = ("0144", "0145", "0146", "0147")
ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "responses"
IMAGES = DEV_DIRECTORY / "ar09_vae" / "images" / "responses"
SCRATCH = DEV_DIRECTORY / "ar09_vae" / "responses"


def directory(name: str) -> Path:
    return research_run_directory("ar09_vae", f"run_{name}")


def weights(name: str, minute: int = 60) -> Path:
    assert name in (BASE, START, *TRIALS)
    assert minute in (20, 40, 60) and (name in TRIALS or minute == 60)
    return (
        directory(name) / "checkpoints" / ("model.pt" if minute == 60 else f"minute_{minute:02}.pt")
    )


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state(name: str, minute: int = 60) -> dict[str, torch.Tensor]:
    """Read the named FP32 state with each encoder and decoder parameter in model order."""
    return torch.load(weights(name, minute), map_location="cpu", weights_only=True, mmap=True)


def signature(data: dict[str, torch.Tensor], prefix: str) -> str:
    """Hash a group of CPU FP32 parameters in module order, independent of strides."""
    result = hashlib.sha256()
    for key, value in data.items():
        if key.startswith(prefix):
            result.update(value.contiguous().numpy())
    return result.hexdigest()


def load(name: str, minute: int = 60, device: str = "cpu") -> torch.nn.Module:
    """Construct the exact local image VAE in FP32 on CPU or BF16 on CUDA."""
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    model = run.build()
    model.load_state_dict(state(name, minute), strict=True)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return (
        model.eval()
        .requires_grad_(False)
        .to(device=device, dtype=dtype, memory_format=torch.channels_last)
    )


def group(key: str) -> str:
    if key.startswith("decoder."):
        return "decoder"
    if key.startswith(("encoder.mid.", "encoder.norm_out.", "encoder.conv_out.")):
        return "tail"
    assert key.startswith(("encoder.conv_in.", "encoder.down."))
    return "early"


def verify(name: str, minute: int = 60) -> dict:
    assert name in TRIALS
    parent = state(START)
    baseline = state(BASE)
    current = state(name, minute)
    assert parent.keys() == current.keys()
    changes = {k: [] for k in ("early", "tail", "decoder")}
    for key, param in parent.items():
        if key.startswith("encoder."):
            assert torch.equal(param, baseline[key])
        updated = current[key]
        assert param.dtype == updated.dtype and torch.isfinite(updated).all()
        before = param.double().square().sum()
        change = (updated.double() - param.double()).square().sum()
        changes[group(key)].append((float(before), float(change)))
    fraction = {}
    for part, values in changes.items():
        should_move = part == "decoder" or (
            name != "0144" and minute >= {"tail": 40, "early": 60}.get(part, 20)
        )
        fraction[part] = (sum(x[1] for x in values) / sum(x[0] for x in values)) ** 0.5
        assert (fraction[part] > 0) == should_move, (part, fraction[part])
    result = dict(
        name=name,
        minute=minute,
        weights=digest(weights(name, minute)),
        base=digest(weights(BASE)),
        parent=digest(weights(START)),
        encoder=signature(current, "encoder."),
        decoder=signature(current, "decoder."),
        relative_change=fraction,
    )
    if minute == 60:
        record = read(directory(name) / "train.json")
        assert record["parent_weights"] == result["parent"] and record["unfreeze"] == (
            name != "0144"
        )
        assert record["initial_decoder"] == signature(parent, "decoder.")
        assert record["initial_encoder"] == signature(parent, "encoder.")
        assert (
            record["final_decoder"] == result["decoder"]
            and record["final_encoder"] == result["encoder"]
        )
    return result


def audit(minute: int) -> None:
    rows = [verify(name, minute) for name in TRIALS]
    if minute == 60:
        summaries = [read(directory(name) / "train.json") for name in TRIALS]
        for key in (
            "first_batch",
            "initial_encoder",
            "initial_decoder",
            "seconds",
            "steps",
            "snapshots",
            "parameters",
            "learning_rates",
            "gram",
            "anchor",
        ):
            assert all(s[key] == summaries[0][key] for s in summaries)
        assert all(3600 <= s["seconds"] < 3605 and s["synchronized"] for s in summaries)
        assert summaries[0]["first_auxiliary"] == summaries[1]["first_auxiliary"]
        assert len({str(s["first_auxiliary"]) for s in summaries}) == 3
        assert [s["auxiliary"] for s in summaries] == ["clean", "clean", "white", "steppe"]
        for s in summaries:
            print(s["steps"], s["seconds"], round(s["peak_gb"], 3), s["snapshots"])
    for row in rows:
        print(row["name"], minute, row["relative_change"], flush=True)
    write_json(
        ROOT / f"controls_{minute}.json",
        dict(rows=rows, common_decoder=rows[0]["decoder"] == rows[1]["decoder"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("minute", type=int, choices=(20, 40, 60))
    audit(parser.parse_args().minute)
