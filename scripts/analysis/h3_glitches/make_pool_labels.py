"""
Unlabelled crop pool for self-supervised edit fitting: random window aligned crops of all generated 2-4 MP latents,
excluding every crop that overlaps a held-out glitch spot (held-out stays unseen).
"""

import json
import random
import sys

from common import Path, load_latent

DIRECTORIES = [
    Path("/home/user/comfyui/output/h3_glitch"),
    Path("/home/user/comfyui/output/h3_user"),
    Path("/home/user/comfyui/output/h3_failure"),
]
CROPS_PER_MEGAPIXEL = 3

if __name__ == "__main__":
    generator = random.Random(1)
    heldout = json.load(open("labels_heldout.json"))
    files = sorted(path for directory in DIRECTORIES for path in directory.glob("*.latent"))
    labels = []
    for path in files:
        height, width = load_latent(path).shape[-2:]
        if height * width <= 64 * 64:
            continue
        count = max(2, round(CROPS_PER_MEGAPIXEL * height * width * 256 / 1e6))
        for _ in range(count):
            for _attempt in range(50):
                row, column = generator.randrange(16, height - 16), generator.randrange(16, width - 16)
                if all(
                    label["latent"] != str(path) or max(abs(label["row"] - row), abs(label["column"] - column)) > 40
                    for label in heldout
                ):
                    labels.append(
                        {
                            "latent": str(path),
                            "name": f"pool_{path.stem[:28]}_{row}_{column}",
                            "row": row,
                            "column": column,
                            "glitch": False,
                        }
                    )
                    break
    json.dump(labels, open(sys.argv[1] if len(sys.argv) > 1 else "labels_pool.json", "w"), indent=1)
    print(len(labels), "crops from", len(files), "latents")
