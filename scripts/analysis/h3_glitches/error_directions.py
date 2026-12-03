"""
Structure of the glitch error in FLUX.2 latent space: 16 px pooled error vectors (output - target, 32 channels) at the
spot window tokens (minus the case's ring mean) versus ordinary error vectors at ring tokens. PCA of both, overlap of
the leading glitch directions with the ordinary error subspace, and the decoded colour of the leading directions.
"""

from trace import ring_mask

import torch
import torch.nn.functional as functional
from common import decode, load_vae
from evaluation import spot_mask
from harness import load_cases, to_comfy_flux

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

TEMPORARY = str(ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches")


def error_vectors(split: str) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """
    returns:
        glitch: [S, 32] spot window error vectors minus the ring mean of their case
        ordinary: [R, 32] ring error vectors minus the ring mean of their case
        per_case: list of [9, 32] glitch vectors per case
    """
    cases = load_cases(f"{TEMPORARY}/cases_{split}.pt")
    outputs = torch.load(f"{TEMPORARY}/baseline_{split}.pt")
    targets = torch.cat([case.target for case in cases])
    error = functional.avg_pool2d(outputs - targets, 2).permute(0, 2, 3, 1)  # [N, 32, 32, C]
    spots, rings = spot_mask(cases), ring_mask(cases)
    glitch, ordinary, per_case = [], [], []
    for index in range(len(cases)):
        ring_mean = error[index][rings[index]].mean(dim=0)
        case_vectors = error[index][spots[index]] - ring_mean
        per_case.append(case_vectors)
        glitch.append(case_vectors)
        ordinary.append(error[index][rings[index]] - ring_mean)
    return torch.cat(glitch), torch.cat(ordinary), per_case


def main() -> None:
    glitch, ordinary, per_case = error_vectors("dev")
    held_glitch, _, held_per_case = error_vectors("heldout")
    print(
        f"rms glitch vector {glitch.pow(2).sum(1).mean().sqrt():.3f}  ordinary {ordinary.pow(2).sum(1).mean().sqrt():.3f}"
    )
    ordinary_covariance = ordinary.T @ ordinary / len(ordinary)
    glitch_covariance = glitch.T @ glitch / len(glitch)
    # generalized eigenproblem: directions with the most glitch energy per unit of ordinary error energy
    whitening = torch.linalg.cholesky(ordinary_covariance + 1e-4 * torch.eye(32))
    inverse = torch.linalg.inv(whitening)
    values, vectors = torch.linalg.eigh(inverse @ glitch_covariance @ inverse.T)
    directions = (inverse.T @ vectors).T.flip(0)  # [32, 32], rows: directions, most glitch specific first
    directions = directions / directions.norm(dim=1, keepdim=True)
    values = values.flip(0)
    print(
        "glitch / ordinary energy ratio of the leading generalized directions:",
        [round(float(value), 2) for value in values[:6]],
    )
    for name, vectors_list in (("dev", per_case), ("held-out", held_per_case)):
        shares = []
        for vectors in vectors_list:
            energy = vectors.pow(2).sum()
            shares.append(round(float((vectors @ directions[:2].T).pow(2).sum() / energy), 2))
        print(f"{name}: share of glitch energy on the top 2 generalized directions per case {shares}")
    ordinary_share = float((ordinary @ directions[:2].T).pow(2).sum() / ordinary.pow(2).sum())
    print(f"ordinary error energy share on the same directions {ordinary_share:.3f}")
    torch.save({"directions": directions, "values": values}, f"{TEMPORARY}/glitch_directions.pt")
    vae = load_vae("flux2-vae_small.safetensors")
    gray = torch.zeros(1, 32, 16, 16)
    for index in range(3):
        for sign in (1.0, -1.0):
            image = decode(vae, to_comfy_flux(gray + sign * 3.0 * directions[index].view(1, 32, 1, 1)))
            print(
                f"direction {index} sign {sign:+.0f}: decoded mean RGB {[round(float(value), 3) for value in image.mean(dim=(0, 1))]}  pixel std {float(image.std(dim=(0, 1)).mean()):.3f}"
            )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
