"""Spot error decomposition along the glitch directions: linear base error vs the network's write (output - base)."""

from trace import ring_mask

import torch
import torch.nn.functional as functional
from evaluation import spot_mask
from harness import load_cases, load_student

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")

if __name__ == "__main__":
    with torch.inference_mode():
        model = load_student()
        directions = torch.load(f"{TEMPORARY}/glitch_directions.pt")["directions"][:3]  # [3, 32]
        for split in ("dev", "heldout", "control"):
            cases = load_cases(f"{TEMPORARY}/cases_{split}.pt")
            outputs = torch.load(f"{TEMPORARY}/baseline_{split}.pt")
            base = torch.cat(
                [model.linear_base(case.source.cuda()).cpu() + model.residual_mean.cpu() for case in cases]
            )
            targets = torch.cat([case.target for case in cases])
            pool = lambda tensor: functional.avg_pool2d(tensor, 2).permute(0, 2, 3, 1)  # [N, 32, 32, C]
            base_error, network_write, total_error = pool(base - targets), pool(outputs - base), pool(outputs - targets)
            spots, rings = spot_mask(cases), ring_mask(cases)
            for name, tensor in (
                ("base error", base_error),
                ("network write", network_write),
                ("total error", total_error),
            ):
                spot_energy = (
                    torch.stack(
                        [(tensor[i][spots[i]] - tensor[i][rings[i]].mean(0)) @ directions.T for i in range(len(cases))]
                    )
                    .pow(2)
                    .mean(dim=(0, 1))
                )
                ring_energy = torch.stack(
                    [
                        ((tensor[i][rings[i]] - tensor[i][rings[i]].mean(0)) @ directions.T).pow(2).mean(0)
                        for i in range(len(cases))
                    ]
                ).mean(0)
                print(
                    f"{split:8s} {name:14s} energy on directions 0/1/2 at spots {[round(float(v), 3) for v in spot_energy]}  ring {[round(float(v), 3) for v in ring_energy]}"
                )
