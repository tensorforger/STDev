"""
Weight-space programming of a glitch detector neuron: one existing feed forward neuron of block BLOCK (the least
important one) is overwritten. Its input weights become the LDA "glitch" direction of the block's feed forward input
(dev spot tokens vs normal pool tokens), its bias puts the GELU threshold at the THRESHOLD_QUANTILE of normal tokens,
its depthwise 3x3 tap becomes the identity, and its output column becomes a corrective write vector w. Only w is fitted
(gradient descent as a fitting tool) on the dev spots with output preservation on normal crops; held-out spots and the
real photo check stay unseen.

usage: python install_neuron.py BLOCK [SHARPNESS] [THRESHOLD_QUANTILE] [PRESERVATION_WEIGHT] [STEPS]
"""

import json
import sys
from trace import contrast_loss

import torch
import torch.nn.functional as functional
from evaluation import spot_mask
from fit_rank1 import model_inputs, outside_spot_mask, prefix, run_from
from harness import load_cases, student_forward
from intervene import Bench, describe
from probe import area_under_curve

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")
REGULARIZATION = 1e-2
NORMAL_TOKENS_PER_CROP = 256


@torch.no_grad()
def feed_forward_inputs(model, block_index: int, cases: list, spots: bool, generator: torch.Generator) -> torch.Tensor:
    """
    returns:
        inputs: [tokens, 768] feed forward inputs (normalized, modulated) at spot window tokens or random inner tokens
    """
    captured = {}
    handle = model.blocks[block_index].feed_forward_input.register_forward_pre_hook(
        lambda module, inputs: captured.__setitem__("x", inputs[0][0])
    )
    values = []
    for case in cases:
        student_forward(model, case.source, case.noise)
        if spots:
            mask = spot_mask([case])[0].repeat_interleave(2, 0).repeat_interleave(2, 1)
        else:
            inner = torch.zeros(48 * 48, dtype=torch.bool)
            inner[torch.randperm(48 * 48, generator=generator)[:NORMAL_TOKENS_PER_CROP]] = True
            mask = torch.zeros(64, 64, dtype=torch.bool)
            mask[8:56, 8:56] = inner.view(48, 48)
        values.append(captured["x"][mask.cuda()].float().cpu())
    handle.remove()
    return torch.cat(values)


@torch.no_grad()
def neuron_importance(model, block_index: int, cases: list) -> torch.Tensor:
    """
    returns:
        importance: [F], mean |post GELU activation| x output column norm over the crops
    """
    captured = {}
    block = model.blocks[block_index]
    handle = block.feed_forward_output.register_forward_pre_hook(
        lambda module, inputs: captured.__setitem__("h", inputs[0])
    )
    total = torch.zeros(block.feed_forward_output.in_features, device="cuda")
    for case in cases:
        student_forward(model, case.source, case.noise)
        total += captured["h"].abs().mean(dim=(0, 1, 2))
    handle.remove()
    return (total / len(cases) * block.feed_forward_output.weight.norm(dim=0)).cpu()


class DetectorNeuron:
    """
    Hook simulation of the installed neuron (victim ablated): adds gelu(sharpness * (x . r - threshold)) * w to the
    feed forward output of the block.
    """

    def __init__(self, block, victim: int, direction: torch.Tensor, threshold: float, sharpness: float) -> None:
        self.block = block
        self.victim = victim
        self.direction = direction.cuda()
        self.threshold = threshold
        self.sharpness = sharpness
        self.write = torch.zeros(block.feed_forward_output.out_features, device="cuda", requires_grad=True)
        self.captured = {}
        self.saved_column = block.feed_forward_output.weight[:, victim].detach().clone()
        with torch.no_grad():
            block.feed_forward_output.weight[:, victim] = 0
        self.handles = [
            block.feed_forward_input.register_forward_pre_hook(
                lambda module, inputs: self.captured.__setitem__("x", inputs[0])
            ),
            block.feed_forward_output.register_forward_hook(
                lambda module, inputs, output: output + self.activation()[..., None] * self.write
            ),
        ]

    def activation(self) -> torch.Tensor:
        return functional.gelu(
            self.sharpness * (self.captured["x"] @ self.direction - self.threshold), approximate="tanh"
        )

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        with torch.no_grad():
            self.block.feed_forward_output.weight[:, self.victim] = self.saved_column

    def install(self) -> dict:
        """Writes the neuron into the real weights (hooks removed); returns the original values for restoring."""
        for handle in self.handles:
            handle.remove()
        block, victim = self.block, self.victim
        original = {
            "input_weight": block.feed_forward_input.weight[victim].clone(),
            "input_bias": block.feed_forward_input.bias[victim].clone(),
            "conv_weight": block.feed_forward_conv.weight[victim].clone(),
            "conv_bias": block.feed_forward_conv.bias[victim].clone(),
            "output_column": self.saved_column.clone(),
        }
        with torch.no_grad():
            block.feed_forward_input.weight[victim] = self.sharpness * self.direction
            block.feed_forward_input.bias[victim] = -self.sharpness * self.threshold
            block.feed_forward_conv.weight[victim] = 0
            block.feed_forward_conv.weight[victim, 0, 1, 1] = 1
            block.feed_forward_conv.bias[victim] = 0
            block.feed_forward_output.weight[:, victim] = self.write.detach()
        return original

    def neuron_values(self) -> dict:
        return {
            "victim": self.victim,
            "input_weight": (self.sharpness * self.direction).cpu(),
            "input_bias": -self.sharpness * self.threshold,
            "output_column": self.write.detach().cpu(),
        }


def restore(block, victim: int, original: dict) -> None:
    with torch.no_grad():
        block.feed_forward_input.weight[victim] = original["input_weight"]
        block.feed_forward_input.bias[victim] = original["input_bias"]
        block.feed_forward_conv.weight[victim] = original["conv_weight"]
        block.feed_forward_conv.bias[victim] = original["conv_bias"]
        block.feed_forward_output.weight[:, victim] = original["output_column"]


def main() -> None:
    block_index = int(sys.argv[1])
    sharpness = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    quantile = float(sys.argv[3]) if len(sys.argv) > 3 else 0.995
    preservation_weight = float(sys.argv[4]) if len(sys.argv) > 4 else 100.0
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    control_direction = len(sys.argv) > 6 and sys.argv[6] == "random"
    bench = Bench()
    model = bench.model
    model.requires_grad_(False)
    block = model.blocks[block_index]
    generator = torch.Generator().manual_seed(0)
    pool = load_cases(f"{TEMPORARY}/cases_pool.pt")
    pool_order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(1))
    normal_cases = [pool[int(index)] for index in pool_order[:60]]
    preserve_cases = (
        load_cases(f"{TEMPORARY}/cases_preserve.pt")
        + bench.splits["control"]
        + [pool[int(index)] for index in pool_order[60:84]]
    )

    dev_x = feed_forward_inputs(model, block_index, bench.splits["dev"], True, generator)
    heldout_x = feed_forward_inputs(model, block_index, bench.splits["heldout"], True, generator)
    normal_x = feed_forward_inputs(model, block_index, normal_cases, False, generator)
    test_x = feed_forward_inputs(model, block_index, load_cases(f"{TEMPORARY}/cases_preserve.pt"), False, generator)
    covariance = torch.cov(normal_x.T)
    covariance += REGULARIZATION * covariance.diagonal().mean() * torch.eye(covariance.shape[0])
    direction = torch.linalg.solve(covariance, dev_x.mean(0) - normal_x.mean(0))
    if control_direction:
        random_direction = torch.randn(direction.shape, generator=generator)
        direction = random_direction - (random_direction @ direction) / (direction @ direction) * direction
    direction = direction / (normal_x @ direction).std()
    threshold = float((normal_x @ direction).quantile(quantile))
    recall = float(((heldout_x @ direction) > threshold).float().mean())
    false_positive = float(((test_x @ direction) > threshold).float().mean())
    auc = area_under_curve(heldout_x @ direction, test_x @ direction)
    print(
        f"block {block_index} detector{' (random control)' if control_direction else ''}: held-out AUC {auc:.3f}, threshold {threshold:.2f} sd, held-out spot token recall {recall:.3f}, normal FPR {false_positive:.4f}",
        flush=True,
    )

    importance = neuron_importance(model, block_index, normal_cases[:20])
    victim = int(importance.argmin())
    print(
        f"victim neuron {victim}: importance {float(importance[victim]):.2e} (median {float(importance.median()):.2e})",
        flush=True,
    )

    neuron = DetectorNeuron(block, victim, direction, threshold, sharpness)
    with torch.inference_mode():
        print(describe("victim ablated only", bench.evaluate([])), flush=True)

    cached = []
    with torch.no_grad():
        for case in bench.splits["dev"] + preserve_cases:
            inputs = model_inputs(model, case)
            tokens = prefix(model, inputs, block_index)
            cached.append((case, inputs, tokens, run_from(model, inputs, tokens, block_index)))
    dev_count = len(bench.splits["dev"])
    baseline_excess = contrast_loss(torch.cat([entry[3] for entry in cached[:dev_count]]), bench.splits["dev"]).sum()
    optimizer = torch.optim.Adam([neuron.write], lr=1e-2)
    for step in range(steps):
        optimizer.zero_grad()
        excess_total, preservation_total = 0.0, 0.0
        for index, (case, inputs, tokens, baseline) in enumerate(cached):
            output = run_from(model, inputs, tokens, block_index)
            keep = outside_spot_mask([case]).cuda()
            preservation = ((output - baseline).pow(2) * keep).sum() / (baseline.pow(2) * keep).sum() / len(cached)
            loss = preservation_weight * preservation
            if index < dev_count:
                excess = contrast_loss(output, [case]).sum() / baseline_excess
                loss = loss + excess
                excess_total += float(excess.detach())
            preservation_total += float(preservation.detach())
            loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            print(
                f"  step {step:3d} dev excess {excess_total:.3f} preservation {preservation_total:.2e} |w| {float(neuron.write.norm()):.2f}",
                flush=True,
            )

    with torch.inference_mode():
        hooked = bench.evaluate([])
    print(describe(f"detector neuron block {block_index}", hooked), flush=True)
    values = neuron.neuron_values()
    original = neuron.install()
    with torch.inference_mode():
        installed = bench.evaluate([])
        dose = {}
        for scale in (0.5, 1.5, 2.0):
            block.feed_forward_output.weight[:, victim] *= scale
            dose[scale] = bench.evaluate([])
            block.feed_forward_output.weight[:, victim] /= scale
            print(describe(f"  dose x{scale}", dose[scale]), flush=True)
    print(describe("installed in weights (check)", installed), flush=True)
    restore(block, victim, original)
    tag = f"b{block_index}_s{sharpness}_q{quantile}_w{int(preservation_weight)}{'_random' if control_direction else ''}"
    torch.save(
        {"block": block_index, "sharpness": sharpness, "threshold": threshold, **values}, f"{TEMPORARY}/neuron_{tag}.pt"
    )
    json.dump(
        {key: value for key, value in installed.items() if key != "outputs"},
        open(f"{TEMPORARY}/neuron_{tag}.json", "w"),
        indent=1,
    )


if __name__ == "__main__":
    main()
