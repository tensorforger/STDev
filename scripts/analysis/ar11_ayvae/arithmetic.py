"""Estimate dense AR11 training FLOPs at recorded image counts and candidate production widths."""

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).parent))
from cost import ROOT, Stage, cost, parse, training
from recipes import BASELINE, PROJECTION
from sizing import CANDIDATES, parameters, run_module

SHAPES = {
    "low": (32, 64, 64),
    "qwen": (64, 64, 64),
    "native": (32, 128, 128),
    "packed": (32, 128, 128),
}
TRANSLATORS = {"qwen": "0016", "native": "0019", "packed": "0018"}


def convolution_gradients(
    gradient: torch.Size,
    inputs: torch.Size,
    kernel: torch.Size,
    bias: object,
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    transposed: bool,
    extra: list[int],
    groups: int,
    mask: list[bool],
    out_shape: object,
) -> int:
    """Count each requested input or weight gradient using the actual per-group kernel width."""
    if transposed or inputs[1] != kernel[1] * groups or gradient[1] != kernel[0]:
        raise ValueError("Expected a standard or depthwise convolution")
    return (
        2
        * gradient[0]
        * math.prod(gradient[2:])
        * math.prod(kernel)
        * (int(mask[0]) + int(mask[1]))
    )


@dataclass(frozen=True)
class Work:
    parameters: int
    source: int
    velocity: int
    training: int

    def forward(self, calls: int = 1) -> int:
        return self.source + calls * self.velocity


def count(model: nn.Module, kind: str) -> Work:
    """Measure one forward and one training pass on meta tensors, including backward matrix products."""
    counter = FlopCounterMode(
        display=False, custom_mapping={torch.ops.aten.convolution_backward: convolution_gradients}
    )
    with counter:
        features = model.source_encoder(torch.empty(1, *SHAPES[kind], device="meta"))
        source = counter.get_total_flops()
        residual = torch.empty(1, 32, 128, 128, device="meta")
        result = model.velocity(
            residual, torch.ones(1, device="meta"), features, torch.empty_like(residual)
        )
        forward = counter.get_total_flops()
        result.sum().backward()
        total = counter.get_total_flops()
    if not (0 < source < forward and 2 < total / forward < 3.2 and result.shape == residual.shape):
        raise ValueError((kind, source, forward, total))
    return Work(parameters(model), source, forward - source, total)


def geometry(sizes: dict) -> dict[str, Work]:
    """Build RGB model and translator variants. No parameters or activation storage are allocated."""
    family = run_module("0029")
    results = {}
    for effort, dimensions in sizes.items():
        with torch.device("meta"):
            results[str(effort)] = count(family.Network(*dimensions), "low")
    depth, width, condition, source_width = sizes[100]
    for key, name in TRANSLATORS.items():
        architecture = run_module(name)
        changes = dict(
            WIDTH=width, MLP_HIDDEN=4 * width, CONDITION_DIM=condition, SOURCE_WIDTH=source_width
        )
        original = {k: getattr(architecture, k) for k in changes}
        try:
            vars(architecture).update(changes)
            with torch.device("meta"):
                results[key] = count(architecture.Network(depth), key)
        finally:
            vars(architecture).update(original)
    return results


def verify_counter() -> None:
    """Verify gradient costs on a standard, a grouped, and a depthwise convolution."""
    for groups in (1, 4, 16):
        for inputs_grad in (True, False):
            with torch.device("meta"):
                layer = nn.Conv2d(16, 16, 3, padding=1, groups=groups)
                data = torch.empty(3, 16, 12, 12, requires_grad=inputs_grad)
                with FlopCounterMode(
                    display=False,
                    custom_mapping={torch.ops.aten.convolution_backward: convolution_gradients},
                ) as counter:
                    layer(data).sum().backward()
                expected = 2 * 3 * 12 * 12 * layer.weight.numel() * (2 + int(inputs_grad))
                if counter.get_total_flops() != expected:
                    raise ValueError((counter.get_total_flops(), expected))


def stage_work(stage: Stage, models: dict[str, Work]) -> dict[str, int]:
    """Count recorded network evaluations only, omitting warmup, verification and evaluation."""
    record = training(stage.run)
    calls = record.get("teacher_evaluations", 0)
    samples = record["samples"]
    if stage.checkpoint != "model":
        milestone = record["milestones"][stage.checkpoint]
        samples = milestone["step"] * record["batch"]
        calls = milestone["teacher_evaluations"]
    full = models["100"]
    students = models["20"].training + models["5"].training
    target = 0
    auxiliary = 0
    if record.get("schedule") == "sequential":
        first = record["milestones"]["minute_05"]["step"] * record["batch"]
        paired = samples - first
        if calls != first * record["teacher_steps"] + paired or paired < 0:
            raise ValueError(f"Inconsistent RF count for {stage}")
        learned = first * full.training + paired * students
        target = first * full.forward(record["teacher_steps"]) + paired * full.forward()
    elif record.get("schedule") == "refinement":
        extra = calls - samples
        if stage.checkpoint == "model" and extra != record["synthetic_updates"] * record["batch"]:
            raise ValueError(f"Unmatched synthetic update counts for {stage}")
        if extra < 0 or extra > 2 * samples:
            raise ValueError(f"Unexpected score calls for {stage}")
        learned = samples * students
        target = calls * full.forward()
        score = models[str(record.get("auxiliary_effort", 100))]
        if (
            "auxiliary_parameters" in record
            and 2 * score.parameters != record["auxiliary_parameters"]
            and models["100"].parameters == training("0000")["parameters"]
        ):
            raise ValueError(f"Synthetic score size mismatch for {stage}")
        auxiliary = extra * score.training
    elif stage.run in ("0044", "0046"):
        learned = sum(
            models["qwen" if key == "qwen" else "packed"].training * value
            for key, value in record["source_samples"].items()
        )
        if (
            stage.checkpoint != "model"
            or calls
            or samples != sum(record["source_samples"].values())
        ):
            raise ValueError(f"Expected a complete two-source pretrain for {stage}")
    else:
        if stage.run in ("0000", "0009"):
            network = full
        elif stage.run in ("0013", "0015"):
            network = models["20" if stage.run == "0013" else "5"]
        elif stage.run in (
            "0016",
            "0018",
            "0019",
            "0020",
            "0022",
            "0056",
            "0057",
            "0058",
            "0059",
        ):
            network = models[
                "qwen"
                if record["source"] == "qwen"
                else "native"
                if record["same_grid"]
                else "packed"
            ]
        else:
            raise ValueError(f"No operation model for run {stage.run}")
        learned = samples * network.training
        if calls:
            count, remainder = divmod(calls, record["teacher_steps"])
            if remainder or count > samples:
                raise ValueError(f"Unexpected number of teacher calls for {stage}")
            teacher = full if stage.run in ("0013", "0015") else network
            target = count * teacher.forward(record["teacher_steps"])
    return dict(train=learned, teacher=target, auxiliary=auxiliary)


def fit_work(run: str, source: str, model: Work) -> int:
    """Count the 30-step teacher trajectories plus cached-source probe calls for a fitted output."""
    folder = PROJECTION / f"full_{run}_{source}"
    info = json.loads((folder / "summary.json").read_text())
    selected = json.loads((folder / f"{info['selected']['2']}.json").read_text())
    weights = ROOT / f"run_{run}" / "checkpoints" / "model.safetensors"
    if (
        source != info["source"]
        or run != info["parent"]
        or info.get("checkpoint", "model") != "model"
        or selected["teacher"] != hashlib.sha256(weights.read_bytes()).hexdigest()
    ):
        raise ValueError(folder)
    return (
        info["full_images"] * info["draws"] * model.source
        + info["image_evaluations"] * model.velocity
    )


def recipe(
    inputs: list[str], models: dict[str, Work], fits: tuple[tuple[str, str, str], ...] = ()
) -> dict:
    """Trace training ancestors once, attributing teacher sampling, score training and analytic calibration separately."""
    stages = cost([parse(value) for value in inputs])["stages"]
    records = {
        run: stage_work(Stage(run, checkpoint), models) for run, checkpoint in stages.items()
    }
    for parent, source, kind in fits:
        if stages.get(parent) != "model":
            raise ValueError("A projection requires its trained parent")
        records[parent + "_" + source] = dict(calibration=fit_work(parent, source, models[kind]))
    work = {
        key: sum(stage.get(key, 0) for stage in records.values())
        for key in ("train", "teacher", "auxiliary", "calibration")
    }
    return dict(total=sum(work.values()), breakdown=work, records=records, stages=stages)


def compare(models: dict[str, Work], families: list[str], direct: list[str] | None) -> dict:
    separate = (("0016", "qwen", "qwen"), ("0019", "flux", "native"))
    joint = (("0044", "qwen", "qwen"), ("0044", "flux", "packed"))
    records = {"baseline": recipe(list(BASELINE), models)}
    for family in families:
        records[family + " separate"] = recipe([family, "0016", "0019"], models, separate)
        records[family + " shared"] = recipe([family, "0044"], models, joint)
        if direct:
            records[family + " direct"] = recipe([family, *direct], models)
    for result in records.values():
        result["saved_percent"] = 100 * (1 - result["total"] / records["baseline"]["total"])
    return dict(models={k: asdict(v) for k, v in models.items()}, recipes=records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("families", nargs="*", default=["0029", "0037@5"])
    parser.add_argument("--direct", nargs=2, metavar=("QWEN", "FLUX"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    verify_counter()
    tables = {}
    for name, sizes in (("proxy", run_module("0029").SIZES), ("candidate", CANDIDATES)):
        models = geometry(sizes)
        if name == "proxy":
            for key, run in {"100": "0000", "20": "0013", "5": "0015", **TRANSLATORS}.items():
                assert models[key].parameters == training(run)["parameters"]
        tables[name] = compare(models, args.families, args.direct)
    if args.json:
        print(json.dumps(tables, indent=2, allow_nan=False))
        return
    print("| Recipe | Proxy PFLOP | Saved | Candidate PFLOP | Saved |")
    print("|---|---:|---:|---:|---:|")
    for key in tables["proxy"]["recipes"]:
        columns = [key]
        for table in tables.values():
            record = table["recipes"][key]
            columns.extend([f"{record['total'] / 1e15:.1f}", f"{record['saved_percent']:.1f}%"])
        print("| " + " | ".join(columns) + " |")


if __name__ == "__main__":
    main()
