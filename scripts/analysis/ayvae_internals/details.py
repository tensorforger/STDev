"""Score the saved 256-pixel Axis inspection crops on CPU with AlexNet LPIPS."""

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import MODELS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import AXIS
from stdev.pipelines.ayvae.pretrain.selection import FOCUS
from stdev.weights import WEIGHTS_BY_NAME

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import log, save
from summarize import PRIMARY


def truth(index: int) -> torch.Tensor:
    """Target cutout at the fixed Axis center, RGB [1,3,256,256] in [0,1]."""
    _, x, y = FOCUS[index]
    frame = cv2.imread(str(AXIS / "ground_truth" / f"{index:04d}.png"))
    rgb = cv2.cvtColor(frame[y - 128 : y + 128, x - 128 : x + 128], cv2.COLOR_BGR2RGB)
    return torch.as_tensor(rgb).permute(2, 0, 1)[None].float().div_(255)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--groups", action="store_true")
    extra.add_argument("--branches", action="store_true")
    args = parser.parse_args()
    suffix = "_groups" if args.groups else ("_branches" if args.branches else "")
    torch.set_num_threads(2)
    weight = WEIGHTS_BY_NAME["alexnet"]
    with (weight.local_directory / weight.check_path).open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02":
        raise ValueError("Unexpected AlexNet weights")
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    perceptual = _LPIPS(net="alex").eval()
    assert perceptual(truth(298), truth(298), normalize=True).abs().max().item() == 0
    files = sorted((PRIMARY / ("rollout" + suffix)).glob("batch_*.npz"))
    if not args.preview:
        assert len(files) == 15
    for path in files:
        destination = PRIMARY / ("details" + suffix) / path.name
        if destination.exists():
            continue
        with np.load(path) as chunk:
            results = []
            inputs = torch.as_tensor(chunk["crops"]).permute(0, 1, 4, 2, 3).float().div_(255)
            for idx, images in zip(chunk["indices"], inputs, strict=True):
                target = truth(int(idx))
                scores = torch.cat(
                    [
                        perceptual(batch, target.expand_as(batch), normalize=True).flatten()
                        for batch in images.split(8)
                    ]
                )
                results.append(scores.numpy())
            save(
                destination,
                names=chunk["names"],
                indices=chunk["indices"],
                scores=np.stack(results),
            )
            log(path.name, len(results), len(chunk["names"]), "LPIPS checks")


if __name__ == "__main__":
    main()
