"""
Functional difference between the base translator and the resolution fine-tune on the glitch crops:
(1) per block, the relative difference of the residual streams (same input, sigma = 1 first step) at glitch spot tokens
    vs normal tokens of the same crops,
(2) first step (sigma = 1) prediction of the clean residual: spot excess already at step 1 vs after 30 steps.

usage: python feature_divergence.py
"""

from trace import contrast_loss

import torch
from evaluation import spot_mask
from harness import load_cases
from residual_distributions import TEMPORARY
from teacher_eval import SETTINGS, load_teacher

from stdev.comfy_nodes.h3_image.sampling import hff_inputs, make_noise, sample_translation


@torch.no_grad()
def first_step(model, case) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """
    returns:
        latents: [1, 32, 64, 64] clean estimate from the sigma = 1 velocity (FLUX.2 model space)
        streams: per block [64, 64, D] residual stream after the block
    """
    source = case.source.cuda().float()
    dtype = next(model.parameters()).dtype
    noise = make_noise(source, SETTINGS.seed, SETTINGS.noise_scale)
    base = model.linear_base(source)
    hff, mask = hff_inputs(SETTINGS.hff, source.device)
    streams = []
    handles = [
        block.register_forward_hook(lambda module, inputs, output: streams.append(output[0].float()))
        for block in model.blocks
    ]
    velocity = model(noise.to(dtype), torch.ones(1, device="cuda"), source.to(dtype), base.to(dtype), hff, mask).float()
    for handle in handles:
        handle.remove()
    return model.from_residual(noise - velocity, base).cpu(), streams


def main() -> None:
    cases = load_cases(f"{TEMPORARY}/cases_dev.pt") + load_cases(f"{TEMPORARY}/cases_heldout.pt")
    models = {name: load_teacher(name) for name in ("base", "resolutions", "input_noise")}
    first = {name: [] for name in models}
    streams = {name: [] for name in models}
    for case in cases:
        for name, model in models.items():
            estimate, block_streams = first_step(model, case)
            first[name].append(estimate)
            streams[name].append(block_streams)
    print("(2) spot excess sum at the first step (sigma = 1 clean estimate) vs full 30 step sampling:")
    for name, model in models.items():
        step_one = contrast_loss(torch.cat(first[name]), cases).sum()
        full = contrast_loss(
            torch.cat(
                [
                    sample_translation(model, case.source.cuda().float(), SETTINGS, SETTINGS.seed, lambda: None).cpu()
                    for case in cases
                ]
            ),
            cases,
        ).sum()
        print(f"  {name:12s} first step {float(step_one):7.1f}   30 steps {float(full):7.1f}")
    spot_tokens = spot_mask(cases).repeat_interleave(2, 1).repeat_interleave(2, 2)  # [N, 64, 64]
    normal_tokens = torch.zeros_like(spot_tokens)
    normal_tokens[:, 8:56, 8:56] = True
    normal_tokens &= ~spot_mask(cases).repeat_interleave(2, 1).repeat_interleave(2, 2)
    print("\n(1) relative residual stream difference to the base after each block, glitch spot tokens / normal tokens:")
    for name in ("resolutions", "input_noise"):
        rows = []
        for block in range(len(models["base"].blocks)):
            spot_values, normal_values = [], []
            for index in range(len(cases)):
                base_stream = streams["base"][index][block]
                difference = (streams[name][index][block] - base_stream).norm(dim=-1) / base_stream.norm(
                    dim=-1
                ).clamp_min(1e-6)
                spot_values.append(difference[spot_tokens[index].cuda()].mean())
                normal_values.append(difference[normal_tokens[index].cuda()].mean())
            spot_mean, normal_mean = float(torch.stack(spot_values).mean()), float(torch.stack(normal_values).mean())
            rows.append(f"{block}: {spot_mean:.3f}/{normal_mean:.3f} ({spot_mean / normal_mean:.2f}x)")
        print(f"  {name:12s} " + "  ".join(rows))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
