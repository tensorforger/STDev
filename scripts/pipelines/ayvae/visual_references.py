"""Run the AR11 oracle and decoded-low bicubic references on the 30 fixed inspection cases."""

import argparse

import cv2
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from stdev.benchmark.image_quality import ImageBenchmarkSet
from stdev.benchmark.latent_upscale import reference_predictor
from stdev.pipelines.ayvae.pretrain.benchmark import visual
from stdev.pipelines.ayvae.pretrain.config import AXIS, RUN, TEACHER, TEACHER_HASH, write_json
from stdev.pipelines.ayvae.pretrain.selection import selection
from stdev.pipelines.ayvae.pretrain.upload import digest
from stdev.training.run_paths import training_run_paths
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=RUN)
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    if digest(TEACHER) != TEACHER_HASH:
        raise ValueError("Unexpected teacher checksum")
    cv2.setNumThreads(1)
    rows = selection(paths)
    data = ImageBenchmarkSet(AXIS, (), 1000)
    for key, name in (("latents", "low"), ("latents_hr", "ay")):
        data.latents[key] = torch.from_numpy(np.load(AXIS / f"{name}_rgb.npy", mmap_mode="c"))
    decoder = SteppeRGBAVAE(TEACHER).model.rgb

    def decode(codes: torch.Tensor) -> torch.Tensor:
        """Posterior means [B,32,h,w] to RGB [B,3,8h,8w] in [0,1] units before clipping."""
        return torch.cat([decoder.decode(chunk.unsqueeze(2)) for chunk in codes.split(4)])

    with SummaryWriter(str(paths.tensorboard / "references")) as writer:
        for name in ("pixel_bicubic", "oracle"):
            predict = reference_predictor(name, decode, data)
            directory = paths.benchmarks / "references" / "visual" / name
            scores = visual(predict, data, directory, rows, writer, name, 0)
            write_json(
                directory / "metrics.json",
                dict(
                    **scores,
                    dataset=AXIS.name,
                    samples=len(rows),
                    reference=name,
                    sampler=None,
                    hff=None,
                    teacher_sha256=TEACHER_HASH,
                ),
            )
            for key, value in scores.items():
                writer.add_scalar(f"visual_{name}/{key}", value, 0)
            print(name, scores, flush=True)


if __name__ == "__main__":
    main()
