"""Cache the 128 px RGB inputs paired with the previous 256 px Imagenette targets."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_imagenette import CACHE, VAES, cache_encoder, prepare

LOW = CACHE / "bilinear_128"
FIRST = ("steppe_teacher", "flux2", "minimax_h3_image", "qwen_image_2_1", "kvae_image_3_0")
ORDER = FIRST + tuple(name for name in VAES if name not in FIRST)


def main() -> None:
    torch.set_num_threads(6)
    LOW.mkdir(parents=True, exist_ok=True)
    batches = prepare()
    manifest = json.loads((CACHE / "manifest.json").read_text())
    manifest.update(side=128, resize="256 px cache RGB to 128 px by OpenCV INTER_LINEAR")
    for split, (images, labels) in batches.items():
        resized = np.stack(
            [
                cv2.resize(image, (128, 128), interpolation=cv2.INTER_LINEAR)
                for image in images.numpy()
            ]
        )
        batches[split] = torch.from_numpy(resized), labels
        manifest["splits"][split]["rgb_sha256"] = hashlib.sha256(resized).hexdigest()
    path = LOW / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Mismatched 128 px pairs")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    for name in ORDER:
        cache_encoder(name, batches, LOW)


if __name__ == "__main__":
    main()
