"""Check the cached split RGB/opaque representation against a direct complete RGBA encode."""

import sys
from pathlib import Path

import numpy as np
import torch

from stdev.pipelines.ayvae.cache import read, read_rows
from stdev.pipelines.ayvae.scaling import DATA
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode import RAW, TEACHER, pixels


@torch.inference_mode()
def main() -> None:
    model = SteppeRGBAVAE(TEACHER)
    rows = read_rows(DATA / "records_0.jsonl")
    for row in rows[::64]:
        source, target, variant = pixels(RAW / row.name / "images" / (row.digest + ".bin"))
        assert row.variant == variant
        low, high, _ = read(row)
        for array, expected in [(source, low), (target, high)]:
            rgba = torch.tensor(np.array(array), device="cuda").float().permute(2, 0, 1)[None] / 255
            if rgba.shape[1] == 3:
                rgba = torch.cat([rgba, torch.ones_like(rgba[:, :1])], 1)
            direct = model.encode_raw(rgba)[:, :, 0].bfloat16().cpu()
            torch.testing.assert_close(direct, expected, rtol=0.0, atol=0.0)
        print(row.name, row.height, row.width, row.variant, "exact", flush=True)


if __name__ == "__main__":
    main()
