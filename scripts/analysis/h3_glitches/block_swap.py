"""
Where the resolution fine-tune's glitch fix lives: parameter groups of h3_ft_resolutions transplanted into the base
translator (and the reverse), spot excess on the 12 labelled glitch crops (30 steps, hff 0.9, seed 4), plus the
relative weight change per group for the resolution fine-tune and the input noise control.

usage: python block_swap.py
"""

import copy
from trace import contrast_loss

import torch
from harness import load_cases
from residual_distributions import TEMPORARY
from teacher_eval import SETTINGS, load_teacher

from stdev.comfy_nodes.h3_image.sampling import sample_translation


def groups(model) -> dict[str, list[str]]:
    names = [name for name, _ in model.named_parameters()]
    result = {
        f"block {index:02d}": [name for name in names if name.startswith(f"blocks.{index}.")]
        for index in range(len(model.blocks))
    }
    result["source_encoder"] = [name for name in names if name.startswith("source_encoder.")]
    result["input_conv"] = [name for name in names if name.startswith("input_conv.")]
    result["conditioning"] = [name for name in names if name.startswith("conditioning.")]
    result["output_head"] = [name for name in names if name.startswith("output")]
    covered = {name for group in result.values() for name in group}
    result["other"] = [name for name in names if name not in covered]
    return {key: value for key, value in result.items() if value}


@torch.no_grad()
def spot_excess(model, cases: list) -> torch.Tensor:
    outputs = torch.cat(
        [
            sample_translation(model, case.source.cuda().float(), SETTINGS, SETTINGS.seed, lambda: None).cpu()
            for case in cases
        ]
    )
    return contrast_loss(outputs, cases)


def main() -> None:
    cases = load_cases(f"{TEMPORARY}/cases_dev.pt") + load_cases(f"{TEMPORARY}/cases_heldout.pt")
    base = load_teacher("base")
    resolutions = load_teacher("resolutions")
    control = load_teacher("input_noise")
    parameter_groups = groups(base)
    base_state = {name: value.clone() for name, value in base.named_parameters()}
    resolution_state = dict(resolutions.named_parameters())
    control_state = dict(control.named_parameters())
    print("relative weight change per group (resolutions / input_noise control):")
    for group, names in parameter_groups.items():
        norm = torch.sqrt(sum(base_state[name].float().pow(2).sum() for name in names))
        change_resolution = (
            torch.sqrt(sum((resolution_state[name].float() - base_state[name].float()).pow(2).sum() for name in names))
            / norm
        )
        change_control = (
            torch.sqrt(sum((control_state[name].float() - base_state[name].float()).pow(2).sum() for name in names))
            / norm
        )
        print(f"  {group:16s} {float(change_resolution):.4f} / {float(change_control):.4f}")
    del control
    torch.cuda.empty_cache()

    base_excess = spot_excess(base, cases)
    resolution_excess = spot_excess(resolutions, cases)
    print(f"\nspot excess sum: base {float(base_excess.sum()):.1f}  resolutions {float(resolution_excess.sum()):.1f}")
    hybrid = copy.deepcopy(base)
    hybrid_parameters = dict(hybrid.named_parameters())

    def load(state_names: dict[str, dict]) -> None:
        with torch.no_grad():
            for name, parameter in hybrid_parameters.items():
                parameter.copy_(base_state[name])
            for source, names in state_names.items():
                state = resolution_state if source == "resolutions" else base_state
                for name in names:
                    hybrid_parameters[name].copy_(state[name])

    def fraction_fixed(excess: torch.Tensor) -> float:
        return float((base_excess.sum() - excess.sum()) / (base_excess.sum() - resolution_excess.sum()))

    print("\nbase + one group from the resolution fine-tune (fraction of the fix recovered):")
    for group, names in parameter_groups.items():
        load({"resolutions": names})
        print(f"  {group:16s} {fraction_fixed(spot_excess(hybrid, cases)):+.3f}", flush=True)
    print("\nresolution fine-tune with one group reset to the base (fraction of the fix kept):")
    all_names = [name for names in parameter_groups.values() for name in names]
    for group, names in parameter_groups.items():
        load({"resolutions": [name for name in all_names if name not in names]})
        print(f"  {group:16s} {fraction_fixed(spot_excess(hybrid, cases)):+.3f}", flush=True)
    print("\nbase + resolution blocks 0..k (cumulative) / blocks k..17:")
    block_groups = [f"block {index:02d}" for index in range(len(base.blocks))]
    for count in (3, 6, 9, 12, 15):
        load({"resolutions": [name for group in block_groups[:count] for name in parameter_groups[group]]})
        early = fraction_fixed(spot_excess(hybrid, cases))
        load({"resolutions": [name for group in block_groups[count:] for name in parameter_groups[group]]})
        late = fraction_fixed(spot_excess(hybrid, cases))
        print(f"  blocks 0..{count - 1}: {early:+.3f}   blocks {count}..17: {late:+.3f}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
