"""
Evaluation for weight edits on the spot cases: latent spot scores (16 px pooled error against the FLUX.2 encoded H3
decode at the spot relative to the crop median), collateral change of the outputs away from the spots, and decoded
contact sheets.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from common import decode, load_vae
from harness import SpotCase, student_forward, to_comfy_flux
from PIL import Image

SPOT_RADIUS = 1


@torch.no_grad()
def run_cases(model, cases: list[SpotCase], batch_size: int = 6) -> torch.Tensor:
    """
    returns:
        outputs: [N, 32, 64, 64], FLUX.2 model space, on the CPU
    """
    outputs = []
    for start in range(0, len(cases), batch_size):
        chunk = cases[start : start + batch_size]
        source = torch.cat([case.source for case in chunk])
        noise = torch.cat([case.noise for case in chunk])
        outputs.append(student_forward(model, source, noise).cpu())
    return torch.cat(outputs)


def pooled_error_map(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    args:
        output, target: [N, 32, 64, 64]
    returns:
        error: [N, 32, 32], channel norm of the 2x2 (16 px) pooled difference, one value per H3 token
    """
    return functional.avg_pool2d(output - target, 2).norm(dim=1)


def spot_mask(cases: list[SpotCase]) -> torch.Tensor:
    """
    returns:
        mask: [N, 32, 32], dtype: torch.bool, True on the (2 SPOT_RADIUS + 1)^2 window around each spot
    """
    mask = torch.zeros(len(cases), 32, 32, dtype=torch.bool)
    for index, case in enumerate(cases):
        row, column = case.spot
        mask[
            index,
            max(0, row - SPOT_RADIUS) : row + SPOT_RADIUS + 1,
            max(0, column - SPOT_RADIUS) : column + SPOT_RADIUS + 1,
        ] = True
    return mask


def spot_scores(outputs: torch.Tensor, cases: list[SpotCase]) -> torch.Tensor:
    """
    returns:
        scores: [N], max pooled error in the spot window divided by the median pooled error of the crop
    """
    error = pooled_error_map(outputs, torch.cat([case.target for case in cases]))
    mask = spot_mask(cases)
    inner = error[:, 4:-4, 4:-4].flatten(1).median(dim=1).values
    return torch.stack([error[index][mask[index]].max() for index in range(len(cases))]) / inner


def collateral_change(outputs: torch.Tensor, baseline: torch.Tensor, cases: list[SpotCase]) -> float:
    """
    returns:
        relative rms change of the outputs outside the spot windows and the 4 token crop border
    """
    keep = ~spot_mask(cases)
    keep[:, :4] = False
    keep[:, -4:] = False
    keep[:, :, :4] = False
    keep[:, :, -4:] = False
    keep = keep.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)[:, None]
    difference = (outputs - baseline).masked_select(keep)
    return float(difference.pow(2).mean().sqrt() / baseline.masked_select(keep).pow(2).mean().sqrt())


def contact_sheet(rows: list[list[torch.Tensor]], path: Path, zoom: int = 2) -> None:
    """
    rows: per case a list of [H, W, 3] images (same size within a row)
    """
    lines = []
    for images in rows:
        line = torch.cat([torch.cat([image, torch.ones(image.shape[0], 3, 3)], dim=1) for image in images], dim=1)
        lines.append(torch.cat([line, torch.ones(3, line.shape[1], 3)]))
    width = max(line.shape[1] for line in lines)
    lines = [functional.pad(line, (0, 0, 0, width - line.shape[1]), value=1.0) for line in lines]
    picture = Image.fromarray((torch.cat(lines).clamp(0, 1).numpy() * 255).astype(np.uint8))
    picture.resize((picture.width * zoom, picture.height * zoom), Image.NEAREST).save(path)


class SpotDecoder:
    """FLUX.2 small decoder views of the spot neighbourhood (9 x 9 H3 tokens)."""

    def __init__(self) -> None:
        self.vae = load_vae("flux2-vae_small.safetensors")

    def views(self, outputs: torch.Tensor, cases: list[SpotCase], radius: int = 4) -> list[torch.Tensor]:
        images = []
        for index, case in enumerate(cases):
            image = decode(self.vae, to_comfy_flux(outputs[index : index + 1]))
            row, column = case.spot
            top, left = max(0, row - radius) * 16, max(0, column - radius) * 16
            images.append(image[top : top + (2 * radius + 1) * 16, left : left + (2 * radius + 1) * 16])
        return images

    @staticmethod
    def reference_views(cases: list[SpotCase], radius: int = 4) -> list[torch.Tensor]:
        views = []
        for case in cases:
            row, column = case.spot
            top, left = max(0, row - radius) * 16, max(0, column - radius) * 16
            views.append(case.reference[top : top + (2 * radius + 1) * 16, left : left + (2 * radius + 1) * 16])
        return views
