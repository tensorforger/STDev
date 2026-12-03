"""
Interpretation of fitted rank-1 edits dW = a b^T: what the edit reads (per head energy of b for attention_output, top
neurons for feed_forward_output) and what it writes (a mapped through the output head to FLUX.2 latent space, its
cosine with the glitch colour directions and its decoded colour).

usage: python interpret_edit.py EDIT_FILE [EDIT_FILE ...]
"""

import sys

import torch
from common import decode, load_vae
from fit_rank1 import resolve
from harness import HFF, load_student, to_comfy_flux

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")


def latent_direction(model, write: torch.Tensor) -> torch.Tensor:
    """
    args:
        write: [768] residual stream direction
    returns:
        direction: [32] first order FLUX.2 latent change per unit write (output norm treated as a fixed scale)
    """
    device = "cuda"
    condition = model.conditioning(
        torch.ones(1, device=device),
        torch.full((1,), HFF, device=device),
        torch.ones(1, dtype=torch.bool, device=device),
        torch.ones(1, device=device),
    )
    _, scale = model.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
    velocity = model.output.weight @ ((1 + scale.flatten()) * write.cuda())
    return -(model.residual_std.flatten() * velocity).cpu()


if __name__ == "__main__":
    with torch.inference_mode():
        model = load_student()
        glitch = torch.load(f"{TEMPORARY}/glitch_directions.pt")["directions"][:3]
        vae = load_vae("flux2-vae_small.safetensors")
        for path in sys.argv[1:]:
            edit = torch.load(path)
            delta = edit["delta"]
            u, s, v = torch.linalg.svd(delta, full_matrices=False)
            write, read = u[:, 0] * s[0], v[0]
            layer, start = resolve(model, edit["layer"])
            relative = float(s[0] / torch.linalg.matrix_norm(layer.weight.float().cpu(), ord=2))
            print(f"\n{edit['layer']}: |dW| {float(s[0]):.4f} = {relative:.3f} of the layer's spectral norm")
            if edit["layer"].endswith("attention_output"):
                head_energy = read.reshape(-1, model.blocks[0].head_dim).pow(2).sum(1)
                print(
                    "  read: share of b energy per head",
                    [round(float(value), 3) for value in head_energy / head_energy.sum()],
                )
            elif edit["layer"].endswith("feed_forward_output"):
                top = read.abs().topk(8)
                print(
                    "  read: top neurons",
                    [(int(index), round(float(read[index]), 3)) for index in top.indices],
                    f"top-8 energy share {float(top.values.pow(2).sum() / read.pow(2).sum()):.2f}",
                )
            if edit["layer"] == "output":
                direction = -(model.residual_std.flatten().cpu() * write)
            elif edit["layer"].endswith("feed_forward_input"):
                print("  (read side edit: write vector lives in the neuron space)")
                top = write.abs().topk(8)
                print(
                    "  neurons whose input changes most",
                    [(int(index), round(float(write[index]), 3)) for index in top.indices],
                )
                continue
            else:
                direction = latent_direction(model, write)
            direction = direction / direction.norm()
            print("  write: |cos| with glitch directions 0/1/2", [round(abs(float(direction @ g)), 3) for g in glitch])
            for sign in (1.0, -1.0):
                image = decode(vae, to_comfy_flux(sign * 3.0 * direction.view(1, 32, 1, 1).expand(1, 32, 16, 16)))
                print(
                    f"  write {sign:+.0f}: decoded mean RGB {[round(float(value), 3) for value in image.mean(dim=(0, 1))]}"
                )
