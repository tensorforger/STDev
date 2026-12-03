"""
Localization of the glitch mechanism in the single step student on the spot cases:
(A) direct effect of every block's attention / feed forward write on the spot error (writes at the spot tokens projected
    on the gradient of the spot error with respect to the final residual stream),
(B) attribution patching (activation x gradient) of every feed forward neuron (post GELU hidden) and attention head,
    summed over the spot tokens: first order estimate of the spot error change when the unit is ablated there.
"""

import sys
from collections import defaultdict

import torch
import torch.nn.functional as functional
from evaluation import spot_mask
from harness import load_cases, load_student, student_forward

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")
LOSS = sys.argv[2] if len(sys.argv) > 2 else "spot"


class Recorder:
    """Hooks storing block writes, post GELU hidden activations and per head attention outputs (with gradients)."""

    def __init__(self, model) -> None:
        self.writes: dict[tuple[int, str], torch.Tensor] = {}
        self.hidden: dict[int, torch.Tensor] = {}
        self.heads: dict[int, torch.Tensor] = {}
        self.final: torch.Tensor | None = None
        self.handles = []
        for index, block in enumerate(model.blocks):
            self.handles.append(block.feed_forward_output.register_forward_pre_hook(self._store_hidden(index)))
            self.handles.append(block.attention_output.register_forward_pre_hook(self._store_heads(index)))
            self.handles.append(block.register_forward_hook(self._store_block(index)))
            self.handles.append(block.register_forward_pre_hook(self._store_block_input(index)))
        self.handles.append(model.output_norm.register_forward_pre_hook(self._store_final))
        self.block_inputs: dict[int, torch.Tensor] = {}

    def _store_hidden(self, index: int):
        def hook(module, inputs):
            inputs[0].retain_grad()
            self.hidden[index] = inputs[0]

        return hook

    def _store_heads(self, index: int):
        def hook(module, inputs):
            inputs[0].retain_grad()
            self.heads[index] = inputs[0]

        return hook

    def _store_block_input(self, index: int):
        def hook(module, inputs):
            self.block_inputs[index] = inputs[0].detach()

        return hook

    def _store_block(self, index: int):
        def hook(module, inputs, output):
            self.writes[(index, "block")] = (output - inputs[0]).detach()

        return hook

    def _store_final(self, module, inputs):
        inputs[0].retain_grad()
        self.final = inputs[0]

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def spot_loss(outputs: torch.Tensor, cases: list) -> torch.Tensor:
    """
    returns:
        loss: [N], squared 16 px pooled error against the target over the spot window of each case
    """
    targets = torch.cat([case.target for case in cases]).to(outputs.device)
    error = functional.avg_pool2d(outputs - targets, 2).pow(2).sum(dim=1)  # [N, 32, 32]
    mask = spot_mask(cases).to(outputs.device)
    return (error * mask).flatten(1).sum(dim=1)


def ring_mask(cases: list, inner: int = 3, outer: int = 5) -> torch.Tensor:
    """
    returns:
        mask: [N, 32, 32], dtype: torch.bool, H3 tokens at Chebyshev distance inner...outer from the spot
    """
    rows = torch.arange(32)[:, None]
    columns = torch.arange(32)[None, :]
    masks = []
    for case in cases:
        distance = torch.maximum((rows - case.spot[0]).abs(), (columns - case.spot[1]).abs())
        masks.append((distance >= inner) & (distance <= outer))
    return torch.stack(masks)


def contrast_loss(outputs: torch.Tensor, cases: list) -> torch.Tensor:
    """
    returns:
        loss: [N], spot window error minus the ring error scaled to the spot window area (spot specific excess)
    """
    targets = torch.cat([case.target for case in cases]).to(outputs.device)
    error = functional.avg_pool2d(outputs - targets, 2).pow(2).sum(dim=1)  # [N, 32, 32]
    spot = spot_mask(cases).to(outputs.device).float()
    ring = ring_mask(cases).to(outputs.device).float()
    spot_area = spot.flatten(1).sum(dim=1)
    ring_mean = (error * ring).flatten(1).sum(dim=1) / ring.flatten(1).sum(dim=1)
    return (error * spot).flatten(1).sum(dim=1) - spot_area * ring_mean


def window_mask_tokens(cases: list, height: int) -> torch.Tensor:
    """
    returns:
        mask: [N, 64, 64, 1] on FLUX tokens of the spot windows
    """
    return spot_mask(cases).repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)[..., None].float()


def heads_to_spatial(heads: torch.Tensor, height: int, width: int, head_count: int, window: int = 8) -> torch.Tensor:
    """
    args:
        heads: [N, windows, t, D] attention output before the projection (windows of the possibly shifted grid)
    returns:
        heads: [N, H, W, head_count, D / head_count] in the (possibly rolled) grid
    """
    count, _, _, dim = heads.shape
    rows, columns = height // window, width // window
    spatial = (
        heads.reshape(count, rows, columns, window, window, dim)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(count, height, width, dim)
    )
    return spatial.reshape(count, height, width, head_count, dim // head_count)


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    cases = load_cases(f"{TEMPORARY}/cases_{split}.pt")
    model = load_student()
    model.requires_grad_(False)
    recorder = Recorder(model)
    head_count = model.blocks[0].heads
    direct = torch.zeros(len(model.blocks), len(cases))
    neuron_scores = {index: [] for index in range(len(model.blocks))}
    head_scores = {index: [] for index in range(len(model.blocks))}
    losses = []
    for case_index, case in enumerate(cases):
        noise = case.noise.cuda().requires_grad_(True)
        outputs = student_forward(model, case.source, noise)
        loss = (contrast_loss if LOSS == "contrast" else spot_loss)(outputs, [case])
        loss.sum().backward()
        losses.append(float(loss))
        mask = window_mask_tokens([case], 64).cuda()
        final_gradient = recorder.final.grad  # [1, H, W, D]
        for index, block in enumerate(model.blocks):
            direct[index, case_index] = float((recorder.writes[(index, "block")] * final_gradient * mask).sum())
            hidden, gradient = recorder.hidden[index], recorder.hidden[index].grad  # [1, H, W, F]
            neuron_scores[index].append(-(hidden * gradient * mask).sum(dim=(1, 2)).detach().cpu())
            heads = heads_to_spatial(recorder.heads[index].detach(), 64, 64, head_count)
            head_gradient = heads_to_spatial(recorder.heads[index].grad, 64, 64, head_count)
            if block.shift:
                heads = torch.roll(heads, (block.shift, block.shift), dims=(1, 2))
                head_gradient = torch.roll(head_gradient, (block.shift, block.shift), dims=(1, 2))
            head_scores[index].append(-(heads * head_gradient * mask[..., None]).sum(dim=(1, 2, 4)).cpu())
        recorder.hidden.clear()
        recorder.heads.clear()
        recorder.writes.clear()
        recorder.final = None
        del outputs, loss
        torch.cuda.empty_cache()
    neuron_scores = {index: torch.cat(values) for index, values in neuron_scores.items()}  # [N, F]
    head_scores = {index: torch.cat(values) for index, values in head_scores.items()}  # [N, heads]
    print("spot losses", [round(value, 2) for value in losses])

    print("\n(A) direct effect of block writes on the spot loss (write . dLoss/dFinal over the spot tokens), per case")
    for index in range(len(model.blocks)):
        print(
            f"block {index:2d} "
            + " ".join(f"{value:8.3f}" for value in direct[index].tolist())
            + f"   sum {direct[index].sum():8.3f}"
        )

    print("\n(B) attribution patching, predicted loss change when ablated at the spot tokens (-a.g), top units")
    total = torch.tensor(losses)
    units = []
    for index in neuron_scores:
        relative = neuron_scores[index] / total[:, None]  # [N, F]
        for neuron in range(relative.shape[1]):
            units.append(
                (
                    float(relative[:, neuron].mean()),
                    int((relative[:, neuron] < -0.02).sum()),
                    f"block {index} neuron {neuron}",
                    relative[:, neuron],
                )
            )
        relative_heads = head_scores[index] / total[:, None]
        for head in range(relative_heads.shape[1]):
            units.append(
                (
                    float(relative_heads[:, head].mean()),
                    int((relative_heads[:, head] < -0.02).sum()),
                    f"block {index} head {head}",
                    relative_heads[:, head],
                )
            )
    units.sort(key=lambda unit: unit[0])
    for mean, count, name, values in units[:30]:
        print(
            f"{name:24s} mean rel. change {mean:7.3f}  cases<-2%: {count}  per case {[round(value, 3) for value in values.tolist()]}"
        )
    per_block = defaultdict(float)
    for mean, _, name, _ in units:
        if mean < 0:
            per_block[name.split(" neuron")[0].split(" head")[0] + (" heads" if "head" in name else " neurons")] += mean
    print("\nsum of negative predicted changes per block / unit type:")
    for name, value in sorted(per_block.items(), key=lambda item: item[1])[:12]:
        print(f"  {name:22s} {value:8.3f}")
    torch.save(
        {"direct": direct, "neurons": neuron_scores, "heads": head_scores, "losses": total},
        f"{TEMPORARY}/trace_{split}_{LOSS}.pt",
    )


if __name__ == "__main__":
    main()
