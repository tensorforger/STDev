"""Re-queue the API prompt embedded in a ComfyUI PNG with an extra SaveLatent on the generator output (node 21)."""

import json
import sys
import urllib.request

from PIL import Image

SERVER = "http://127.0.0.1:8189"


def main() -> None:
    png_path, prefix = sys.argv[1], sys.argv[2]
    prompt = json.loads(Image.open(png_path).info["prompt"])
    prompt = {
        key: node for key, node in prompt.items() if node["class_type"] not in ("SaveImage", "Image Comparer (rgthree)")
    }
    prompt["save_latent"] = {"class_type": "SaveLatent", "inputs": {"samples": ["21", 0], "filename_prefix": prefix}}
    request = urllib.request.Request(
        f"{SERVER}/prompt", data=json.dumps({"prompt": prompt}).encode(), headers={"Content-Type": "application/json"}
    )
    print(urllib.request.urlopen(request).read()[:200])


if __name__ == "__main__":
    main()
