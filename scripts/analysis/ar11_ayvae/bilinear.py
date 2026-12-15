"""Measure the gallery's direct RGB bilinear reference on all of Axis v1 using the AR11 quality evaluator."""

import json
import sys
import time
from pathlib import Path

import cv2
import torch

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, MODELS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from axis_examples import AXIS, DESTINATION, EXAMPLES, pixels, rgb_baseline


@torch.no_grad()
def main() -> None:
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    data = ImageBenchmarkSet(AXIS, ())
    assert len(data) == 1000 and data.sample_names == [f"{i:04d}" for i in range(len(data))]
    selected = {row[0] for row in EXAMPLES}
    evaluator = build_fid_evaluator(data, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """[B] CPU sample indices to [B,3,1024,1024] RGB FP32 on CUDA, rounded to bytes in [0,1]."""
        codes = []
        for index in indices.tolist():
            result = (rgb_baseline(index) * 255).round().byte()
            if index in selected:
                file = DESTINATION / "bilinear" / f"{index:04d}.png"
                if file.exists():
                    torch.testing.assert_close(
                        result, (pixels(file) * 255).round().byte(), rtol=0, atol=0
                    )
            codes.append(result)
        return torch.stack(codes).cuda().float().div_(255)

    result = evaluate_quality(predict, data, evaluator, 1024, None, 0)
    report = dict(
        dataset=AXIS.name,
        source="512px RGB",
        images=len(data),
        reference="bilinear",
        hff=False,
        align_corners=False,
        seconds=time.monotonic() - start,
        **result,
    )
    DESTINATION.mkdir(exist_ok=True, parents=True)
    (DESTINATION / "bilinear_1k.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    main()
