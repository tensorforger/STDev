"""
Unsupervised check for outlier activations at the glitch spots: per block, z-scores of residual stream channels
(block outputs) and post GELU feed forward neurons at the spot window tokens relative to the crop distribution;
units with extreme z-scores across many glitch cases (and not in the control crops) are reported.
"""

import sys

import torch
from evaluation import spot_mask
from harness import load_cases, load_student, student_forward

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")


@torch.no_grad()
def collect(model, cases: list) -> dict[str, torch.Tensor]:
    """
    returns:
        name -> [N, units] max |z| over the spot window tokens (z relative to the inner crop tokens of the same case)
    """
    storage: dict[str, torch.Tensor] = {}
    handles = []
    for index, block in enumerate(model.blocks):
        handles.append(
            block.register_forward_hook(
                lambda module, inputs, output, index=index: storage.__setitem__(f"residual {index}", output.detach())
            )
        )
        handles.append(
            block.feed_forward_output.register_forward_pre_hook(
                lambda module, inputs, index=index: storage.__setitem__(f"neuron {index}", inputs[0].detach())
            )
        )
    results: dict[str, list] = {}
    for case in cases:
        student_forward(model, case.source, case.noise)
        mask = spot_mask([case])[0].repeat_interleave(2, 0).repeat_interleave(2, 1).cuda()  # [64, 64]
        inner = torch.zeros(64, 64, dtype=torch.bool, device="cuda")
        inner[8:-8, 8:-8] = True
        inner &= ~mask
        for name, activation in storage.items():
            values = activation[0]  # [64, 64, units]
            mean = values[inner].mean(dim=0)
            std = values[inner].std(dim=0) + 1e-6
            z = ((values[mask] - mean) / std).abs().max(dim=0).values
            results.setdefault(name, []).append(z.cpu())
    for handle in handles:
        handle.remove()
    return {name: torch.stack(values) for name, values in results.items()}


def main() -> None:
    model = load_student()
    glitch = collect(model, load_cases(f"{TEMPORARY}/cases_dev.pt") + load_cases(f"{TEMPORARY}/cases_heldout.pt"))
    control = collect(model, load_cases(f"{TEMPORARY}/cases_control.pt"))
    threshold = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    rows = []
    for name in glitch:
        glitch_hits = (glitch[name] > threshold).sum(dim=0)  # [units]
        control_hits = (control[name] > threshold).sum(dim=0)
        for unit in torch.nonzero(glitch_hits >= 4).flatten().tolist():
            rows.append(
                (
                    int(glitch_hits[unit]),
                    int(control_hits[unit]),
                    name,
                    unit,
                    float(glitch[name][:, unit].median()),
                    float(control[name][:, unit].median()),
                )
            )
    rows.sort(key=lambda row: (-row[0], row[1]))
    print(
        f"units with |z| > {threshold} at the spot in >= 4 of {len(next(iter(glitch.values())))} glitch cases (control hits of 5)"
    )
    for glitch_hits, control_hits, name, unit, glitch_median, control_median in rows[:40]:
        print(
            f"  {name:12s} unit {unit:4d}  glitch {glitch_hits:2d}  control {control_hits}  median |z| glitch {glitch_median:5.1f} control {control_median:5.1f}"
        )
    for name in ("residual", "neuron"):
        layers = [key for key in glitch if key.startswith(name)]
        print(
            name,
            "mean max|z| per block glitch / control:",
            [
                (
                    key.split()[1],
                    round(float(glitch[key].max(dim=1).values.mean()), 1),
                    round(float(control[key].max(dim=1).values.mean()), 1),
                )
                for key in layers
            ],
        )


if __name__ == "__main__":
    main()
