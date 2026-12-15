"""Compare the same validation images across all Steppe models using the saved predictions."""

import json
import sys

import cv2
import matplotlib.pyplot as pyplot
import torch
from safetensors.torch import load_file

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
from encode_imagenette import SOURCE, resize
from imagenette_dit_eval import decode
from imagenette_steppe import CACHE, OUTPUT, VAES


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(4)
    validation = json.loads((CACHE / "manifest.json").read_text())["splits"]["val"]
    indices = [validation["labels"].index(i) for i in range(10)]
    photos = [resize(SOURCE / validation["paths"][i]) for i in indices]
    low = [cv2.resize(image, (128, 128), interpolation=cv2.INTER_LINEAR) for image in photos]
    results = json.loads((OUTPUT / "results.json").read_text())["results"]
    figure, axes = pyplot.subplots(len(results) + 2, 10, figsize=(17, 24))
    figure.subplots_adjust(
        left=0.165, right=0.996, top=0.96, bottom=0.005, wspace=0.025, hspace=0.03
    )
    figure.text(0.01, 0.982, "Steppe 2×   /   Imagenette", fontsize=20, weight="bold")
    figure.text(
        0.01,
        0.968,
        "First validation photo per class    •    128 → 256 px    •    32,768 updates    •    30 Euler steps    •    FID over all 3,925 photos",
        fontsize=12,
    )

    def show(index: int, title: str, images: list) -> None:
        for axis, image in zip(axes[index], images, strict=True):
            axis.imshow(image, interpolation="nearest")
            axis.set_axis_off()
        axes[index, 0].text(
            -0.10,
            0.5,
            title,
            ha="right",
            va="center",
            transform=axes[index, 0].transAxes,
            fontsize=11,
        )

    show(0, "Original 256²", photos)
    show(1, "Input 128²", low)
    for index, row in enumerate(results, 2):
        codes = load_file(OUTPUT / row["encoder"] / "upscaled.safetensors")["latents"][
            indices
        ].cuda()
        images = decode(row["vae"], VAES[row["vae"]].load().eval(), codes)
        images = images.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        show(index, f"{row['label']}\nFID {row['fid']:.3f}", list(images))
    figure.savefig(OUTPUT / "comparison.png", dpi=190)
    pyplot.close(figure)


if __name__ == "__main__":
    main()
