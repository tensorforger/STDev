"""Extra preservation crops: random positions of the 2-4 MP failure images, away from labelled spots."""

import json
import random

from common import Path, load_latent

FAILURE = Path("/home/user/comfyui/output/h3_failure")

if __name__ == "__main__":
    generator = random.Random(0)
    labelled = json.load(open("labels_dev.json")) + json.load(open("labels_heldout.json"))
    files = sorted(path for path in FAILURE.glob("*.latent") if "1024x1024" not in path.name)
    labels = []
    for path in generator.sample(files, 8):
        height, width = load_latent(path).shape[-2:]
        while True:
            row, column = generator.randrange(16, height - 16), generator.randrange(16, width - 16)
            if all(
                label["latent"] != str(path) or max(abs(label["row"] - row), abs(label["column"] - column)) > 24
                for label in labelled
            ):
                break
        labels.append(
            {"latent": str(path), "name": f"preserve_{path.stem[:24]}", "row": row, "column": column, "glitch": False}
        )
    json.dump(labels, open("labels_preserve.json", "w"), indent=1)
    print(len(labels))
