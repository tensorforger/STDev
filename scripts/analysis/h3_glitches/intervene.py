"""
Causal tests of weight edits on the spot cases. An edit scales weight columns in place (restored afterwards):
("neuron", block, unit, alpha) scales column `unit` of feed_forward_output (the neuron's write), ("head", block, head,
alpha) scales the head's column block of attention_output. Reports the spot excess (contrast loss) on dev / held-out
glitch cases relative to the unedited model and the collateral change on control crops and away from the spots.
"""

from contextlib import contextmanager
from trace import contrast_loss

import torch
from evaluation import collateral_change, run_cases, spot_scores
from harness import load_cases, load_student

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")


@contextmanager
def edited(model, edits: list[tuple]):
    saved = []
    with torch.no_grad():
        for kind, block_index, unit, alpha in edits:
            block = model.blocks[block_index]
            if kind == "neuron":
                weight = block.feed_forward_output.weight
                columns = slice(unit, unit + 1)
            else:
                weight = block.attention_output.weight
                columns = slice(unit * block.head_dim, (unit + 1) * block.head_dim)
            saved.append((weight, columns, weight[:, columns].clone()))
            weight[:, columns] *= alpha
    try:
        yield
    finally:
        with torch.no_grad():
            for weight, columns, original in reversed(saved):
                weight[:, columns] = original


class Bench:
    """Cached cases and unedited outputs."""

    def __init__(self) -> None:
        self.model = load_student()
        self.splits = {split: load_cases(f"{TEMPORARY}/cases_{split}.pt") for split in ("dev", "heldout", "control")}
        self.baseline = {split: run_cases(self.model, cases) for split, cases in self.splits.items()}
        self.baseline_excess = {
            split: contrast_loss(self.baseline[split], self.splits[split]) for split in ("dev", "heldout")
        }

    def evaluate(self, edits: list[tuple]) -> dict:
        with edited(self.model, edits):
            outputs = {split: run_cases(self.model, cases) for split, cases in self.splits.items()}
        result = {}
        for split in ("dev", "heldout"):
            excess = contrast_loss(outputs[split], self.splits[split])
            result[f"{split}_excess"] = float(excess.sum() / self.baseline_excess[split].sum())
            result[f"{split}_cases_improved"] = int((excess < self.baseline_excess[split]).sum())
            result[f"{split}_spot_score"] = float(spot_scores(outputs[split], self.splits[split]).mean())
            result[f"{split}_collateral"] = collateral_change(outputs[split], self.baseline[split], self.splits[split])
        control_change = (outputs["control"] - self.baseline["control"]).pow(2).mean().sqrt() / self.baseline[
            "control"
        ].pow(2).mean().sqrt()
        result["control_change"] = float(control_change)
        result["outputs"] = outputs
        return result


def describe(name: str, result: dict) -> str:
    return (
        f"{name:34s} dev excess {result['dev_excess']:6.3f} ({result['dev_cases_improved']}/6) "
        f"held-out {result['heldout_excess']:6.3f} ({result['heldout_cases_improved']}/6)  "
        f"spot score dev {result['dev_spot_score']:.2f} held {result['heldout_spot_score']:.2f}  "
        f"collateral {result['dev_collateral']:.4f} control {result['control_change']:.4f}"
    )


if __name__ == "__main__":
    bench = Bench()
    print(describe("baseline", bench.evaluate([])))
    candidates = {
        "head 12.11": [("head", 12, 11, 0.0)],
        "head 3.3": [("head", 3, 3, 0.0)],
        "head 15.6": [("head", 15, 6, 0.0)],
        "head 0.10": [("head", 0, 10, 0.0)],
        "head 3.6": [("head", 3, 6, 0.0)],
        "head 9.5": [("head", 9, 5, 0.0)],
        "neuron 15.969": [("neuron", 15, 969, 0.0)],
        "neuron 7.1171": [("neuron", 7, 1171, 0.0)],
        "neuron 10.1519": [("neuron", 10, 1519, 0.0)],
        "neuron 8.333": [("neuron", 8, 333, 0.0)],
        "neuron 5.1938": [("neuron", 5, 1938, 0.0)],
        "neuron 16.1067": [("neuron", 16, 1067, 0.0)],
        "neuron 1.489": [("neuron", 1, 489, 0.0)],
        "neuron 12.1479": [("neuron", 12, 1479, 0.0)],
    }
    with torch.inference_mode():
        for name, edits in candidates.items():
            print(describe(name, bench.evaluate(edits)), flush=True)
