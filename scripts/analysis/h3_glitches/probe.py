"""
Linear probes for "glitchiness": per layer (residual stream after every block, concatenated head outputs before
attention_output), an LDA direction separating dev spot tokens from normal tokens (preservation / control crops) and
its AUC on held-out spot tokens against unseen normal tokens. Saves the directions for edit construction.
"""

from trace import heads_to_spatial

import torch
from evaluation import spot_mask
from harness import load_cases, load_student, student_forward

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")
NORMAL_TOKENS_PER_CROP = 256
REGULARIZATION = 1e-2


@torch.no_grad()
def collect(model, cases: list, spots: bool, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """
    returns:
        layer name -> [tokens, D] activations at the spot window FLUX tokens (spots) or random inner tokens
    """
    storage: dict[str, torch.Tensor] = {}
    handles = []
    for index, block in enumerate(model.blocks):
        handles.append(
            block.register_forward_hook(
                lambda module, inputs, output, index=index: storage.__setitem__(f"residual {index:02d}", output[0])
            )
        )
        handles.append(
            block.attention_output.register_forward_pre_hook(
                lambda module, inputs, index=index: storage.__setitem__(f"heads {index:02d}", inputs[0])
            )
        )
    result: dict[str, list] = {}
    for case in cases:
        student_forward(model, case.source, case.noise)
        if spots:
            mask = spot_mask([case])[0].repeat_interleave(2, 0).repeat_interleave(2, 1)
        else:
            inner = torch.zeros(48 * 48, dtype=torch.bool)
            inner[torch.randperm(48 * 48, generator=generator)[:NORMAL_TOKENS_PER_CROP]] = True
            mask = torch.zeros(64, 64, dtype=torch.bool)
            mask[8:56, 8:56] = inner.view(48, 48)
        mask = mask.cuda()
        for name, activation in storage.items():
            if name.startswith("heads"):
                block = model.blocks[int(name.split()[1])]
                spatial = heads_to_spatial(activation, 64, 64, block.heads).flatten(-2)[0]
                if block.shift:
                    spatial = torch.roll(spatial, (block.shift, block.shift), dims=(0, 1))
            else:
                spatial = activation
            result.setdefault(name, []).append(spatial[mask].float().cpu())
    for handle in handles:
        handle.remove()
    return {name: torch.cat(values) for name, values in result.items()}


def area_under_curve(positive: torch.Tensor, negative: torch.Tensor) -> float:
    scores = torch.cat([positive, negative])
    ranks = scores.argsort().argsort().float() + 1
    return float(
        (ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))
    )


def main() -> None:
    model = load_student()
    generator = torch.Generator().manual_seed(0)
    preserve = load_cases(f"{TEMPORARY}/cases_preserve.pt") + load_cases(f"{TEMPORARY}/cases_control.pt")
    pool = load_cases(f"{TEMPORARY}/cases_pool.pt")
    pool_generator = torch.Generator().manual_seed(1)
    normal_fit_cases = [pool[int(index)] for index in torch.randperm(len(pool), generator=pool_generator)[:60]]
    normal_test_cases = preserve
    dev_spots = collect(model, load_cases(f"{TEMPORARY}/cases_dev.pt"), True, generator)
    heldout_spots = collect(model, load_cases(f"{TEMPORARY}/cases_heldout.pt"), True, generator)
    normal_fit = collect(model, normal_fit_cases, False, generator)
    normal_test = collect(model, normal_test_cases, False, generator)
    directions = {}
    print("layer          dev AUC  held-out AUC  held-out AUC (activation norm baseline)")
    for name in dev_spots:
        positive, negative = dev_spots[name], normal_fit[name]
        mean_difference = positive.mean(0) - negative.mean(0)
        covariance = (
            torch.cov(negative.T)
            + REGULARIZATION * torch.eye(negative.shape[1]) * torch.cov(negative.T).diagonal().mean()
        )
        direction = torch.linalg.solve(covariance, mean_difference)
        direction = direction / (negative @ direction).std()
        center = float((negative @ direction).mean())
        dev_auc = area_under_curve(positive @ direction, negative @ direction)
        heldout_auc = area_under_curve(heldout_spots[name] @ direction, normal_test[name] @ direction)
        norm_auc = area_under_curve(heldout_spots[name].norm(dim=1), normal_test[name].norm(dim=1))
        directions[name] = {"direction": direction, "center": center}
        print(f"{name:12s}   {dev_auc:.3f}    {heldout_auc:.3f}         {norm_auc:.3f}")
    torch.save(directions, f"{TEMPORARY}/probe_directions.pt")


if __name__ == "__main__":
    main()
