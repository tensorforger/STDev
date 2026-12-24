"""Check H3 reference batching against serial native diffusers decode on training data."""

import inspect
import json
import sys

import numpy as np
import torch
from torch import Tensor

from stdev.benchmark.profiling import measure_latency
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from references import H3, h3_decoder


def check(key: str, codes: Tensor) -> dict:
    """Compare nominal unit-range RGB from serial and batched tiles for one [1,24,64,64] FP32 mean."""
    batched = h3_decoder(key)
    adapter = inspect.getclosurevars(batched).nonlocals["decode"]
    configuration = inspect.getclosurevars(adapter).nonlocals
    model = configuration["model"]

    def serial() -> Tensor:
        """Use the native tiled decode entry point and return [1,3,1024,1024] FP32 unit-range RGB."""
        raw = codes * configuration["deviation"] + configuration["mean"]
        if configuration["pruna"]:
            raw = raw[:, :, None]
        pixels = model.decode(raw.bfloat16(), return_dict=False)[0]
        if configuration["pruna"]:
            pixels = pixels[:, :, 0]
        return pixels.float() * configuration["scale"] + configuration["center"]

    expected = serial()
    predicted = batched(codes)
    difference = predicted - expected
    return dict(
        key=key,
        serial_ms=measure_latency(serial, 2, 5)["mean"],
        batched_ms=measure_latency(lambda: batched(codes), 2, 5)["mean"],
        maximum=difference.abs().max().item(),
        mean_absolute=difference.abs().mean().item(),
        rmse=difference.square().mean().sqrt().item(),
    )


@torch.inference_mode()
def main() -> None:
    path = TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k" / "h3_000.npy"
    inputs = torch.tensor(np.load(path, mmap_mode="r")[:1], device="cuda", dtype=torch.float32)
    rows = []
    for name in H3.values():
        row = check(name, inputs)
        print(row, flush=True)
        rows.append(row)
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tile_controls.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
