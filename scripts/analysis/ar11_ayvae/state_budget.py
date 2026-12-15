"""Count resident model and optimizer tensors for AR11 scaling, excluding activations and workspaces."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from cost import training
from sizing import CANDIDATES, parameters, run_module

GIB = 2**30


def capacity(counts: dict[int, int]) -> dict[str, int]:
    """Count FP32 AdamW training states and BF16 inference copies in bytes.

    The DMD step holds the medium gradient while updating the tiny path's
    auxiliary. Both auxiliary networks keep moments. Each discards its
    gradients as soon as its optimizer has stepped.
    """
    full, medium, tiny = (counts[k] for k in (100, 20, 5))
    students = medium + tiny
    full_score = 2 * full
    export_copy = 4 * full
    auxiliary_idle = 12 * full
    auxiliary_gradient = 4 * full
    shared = export_copy + 2 * full_score
    paired = 16 * students
    resident = shared + 2 * auxiliary_idle
    dmd_peak = resident + max(paired, 12 * students + 4 * medium + auxiliary_gradient)

    def residual_peak(auxiliary: int) -> int:
        return (
            2 * full_score
            + 2 * 12 * auxiliary
            + max(paired, 12 * students + 4 * medium + 4 * auxiliary)
        )

    if residual_peak(full) != dmd_peak - export_copy:
        raise ValueError("Full auxiliary accounting differs")
    return dict(
        pretrain=16 * full,
        full_rf=16 * full + full_score,
        regression_only=paired + full_score,
        regression_0053=shared + paired + 2 * 4 * full,
        dmd_idle=resident + 12 * students,
        dmd_peak=dmd_peak,
        without_export=dmd_peak - export_copy,
        one_auxiliary_resident=dmd_peak - export_copy - auxiliary_idle,
        medium_residual_scores=residual_peak(medium),
        tiny_residual_scores=residual_peak(tiny),
    )


def verify() -> None:
    """Check the DMD state count against tensors during two small AdamW updates."""
    widths = {100: 57, 20: 13, 5: 3}
    full = widths[100]
    compact = [nn.Parameter(torch.ones(widths[k])) for k in (20, 5)]
    auxiliary = [nn.Parameter(torch.ones(full)) for _ in range(2)]
    frozen = [
        torch.empty(full),
        torch.empty(full, dtype=torch.bfloat16),
        torch.empty(full, dtype=torch.bfloat16),
    ]
    optimizers = [
        torch.optim.AdamW(parameters, foreach=False)
        for parameters in (compact, auxiliary[:1], auxiliary[1:])
    ]

    def count_bytes() -> int:
        values = list(frozen)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    values.append(parameter)
                    if parameter.grad is not None:
                        values.append(parameter.grad)
                    values.extend(
                        tensor
                        for name, tensor in optimizer.state.get(parameter, {}).items()
                        if name != "step"
                    )
        return sum(t.numel() * t.element_size() for t in values)

    expected = capacity(widths)
    peak = 0
    for _ in range(2):
        optimizers[0].zero_grad(set_to_none=True)
        for i in range(2):
            auxiliary[i].sum().backward()
            optimizers[i + 1].step()
            peak = max(peak, count_bytes())
            optimizers[i + 1].zero_grad(set_to_none=True)
            compact[i].sum().backward()
        optimizers[0].step()
        peak = max(peak, count_bytes())
    optimizers[0].zero_grad(set_to_none=True)
    if peak != expected["dmd_peak"] or count_bytes() != expected["dmd_idle"]:
        raise ValueError((peak, count_bytes(), expected))


def estimate(sizes: dict[int, tuple[int, int, int, int]]) -> dict:
    architecture = run_module("0053")
    with torch.device("meta"):
        networks = {
            effort: architecture.Network(*dimensions) for effort, dimensions in sizes.items()
        }
        counts = {effort: parameters(model) for effort, model in networks.items()}
    blocks = {effort: width * depth for effort, (depth, width, _, _) in sizes.items()}
    return dict(
        counts=counts,
        state_gib={key: value / GIB for key, value in capacity(counts).items()},
        bf16_block_inputs_gib={
            str(batch): {str(k): b * batch * 128**2 * 2 / GIB for k, b in blocks.items()}
            for batch in (1, 4)
        },
    )


def measured() -> dict[str, float]:
    result = {}
    for run in ("0000", "0009", "0053"):
        history = training(run)["history"]
        for stage in dict.fromkeys(r.get("stage", 0) for r in history):
            rows = [row for row in history if row.get("stage", 0) == stage]
            name = run + ("_" + str(stage) if stage else "")
            result[name] = max(row["peak_gib"] for row in rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    verify()
    proxy = estimate(run_module("0053").SIZES)
    candidates = estimate(CANDIDATES)
    if sum(proxy["counts"].values()) != training("0053")["parameters"]:
        raise ValueError("Parameter mismatch")
    peaks = measured()
    for key, run in (
        ("pretrain", "0000"),
        ("full_rf", "0009"),
        ("regression_0053", "0053_1"),
        ("dmd_peak", "0053_2"),
    ):
        if proxy["state_gib"][key] >= peaks[run]:
            raise ValueError("State exceeds recorded allocation")
    if args.json:
        print(
            json.dumps(dict(proxy=proxy, candidates=candidates, measured_peaks_gib=peaks), indent=2)
        )
        return
    print("| State only, GiB | Proxy | Candidate |")
    print("|---|---:|---:|")
    for key, value in proxy["state_gib"].items():
        print(f"| {key} | {value:.3f} | {candidates['state_gib'][key]:.3f} |")
    print("Proxy allocated peaks in GiB", peaks)
    for name, estimate_record in [("Proxy", proxy), ("Candidate", candidates)]:
        print(
            name,
            "BF16 storage for one input per block, GiB",
            estimate_record["bf16_block_inputs_gib"],
        )


if __name__ == "__main__":
    main()
