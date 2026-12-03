import re
from pathlib import Path

import cv2
import numpy as np
import torch
from stdev.data.image_tools import crop_maximal_rectangle
from tqdm import tqdm

from stdev.hff import immerkaer

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIRECTORY = REPOSITORY_ROOT / "data" / "sources" / "relaion_high_resolution_subset"
IMMERKAER_PATH = REPOSITORY_ROOT / "src" / "stdev" / "hff" / "immerkaer.py"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CALIBRATION_SIZE = 1024
COMPARISON_SIZES = (1024, 512, 256)
QUANTILE_COUNT = 101


def load_image(image_path: Path, size: int) -> torch.Tensor:
    """
    returns:
        image: [3, size, size], channel_order: RGB, pixel_values: [0...1], dtype: float32
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    image = crop_maximal_rectangle(
        image, target_height=CALIBRATION_SIZE, target_width=CALIBRATION_SIZE
    )
    if size != CALIBRATION_SIZE:
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def compute_values(image_paths: list[Path], size: int) -> np.ndarray:
    values = []
    for image_path in tqdm(image_paths, desc=f"raw immerkaer @ {size}"):
        image = load_image(image_path, size).unsqueeze(0)
        values.append(immerkaer.compute_raw_immerkaer(image).item())
    return np.array(values, dtype=np.float64)


def main() -> None:
    image_paths = sorted(
        path for path in DATASET_DIRECTORY.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"Found {len(image_paths)} images")

    levels = np.linspace(0.0, 1.0, QUANTILE_COUNT)
    quantiles_by_size = {}
    for size in COMPARISON_SIZES:
        values = compute_values(image_paths, size)
        quantiles_by_size[size] = np.quantile(values, levels)

    print("quantile level: " + " ".join(f"{size:>10d}" for size in COMPARISON_SIZES))
    for level in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        index = int(round(level * (QUANTILE_COUNT - 1)))
        print(
            f"{level:>14.2f}: "
            + " ".join(f"{quantiles_by_size[size][index]:10.5f}" for size in COMPARISON_SIZES)
        )

    table = quantiles_by_size[CALIBRATION_SIZE]
    formatted = "\n".join(f"    {value:.8f}," for value in table)
    replacement = f"IMMERKAER_QUANTILES: tuple[float, ...] = (\n{formatted}\n)"
    source = IMMERKAER_PATH.read_text()
    updated, count = re.subn(
        r"IMMERKAER_QUANTILES: tuple\[float, \.\.\.\] = \(.*?\)\n",
        replacement + "\n",
        source,
        flags=re.DOTALL,
    )
    if count != 1:
        raise RuntimeError("Could not locate IMMERKAER_QUANTILES in immerkaer.py")
    IMMERKAER_PATH.write_text(updated)
    print(f"Wrote {QUANTILE_COUNT} quantiles calibrated at {CALIBRATION_SIZE} px")


if __name__ == "__main__":
    main()
