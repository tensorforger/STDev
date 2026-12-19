"""Paired reconstruction checks at non-square sizes on 128 held-out source files."""

import cv2
import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.config import TEACHER, write_json
from stdev.pipelines.ayvae.translator import ROOT, align, restore, run, sample
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE
from stdev.weights import WEIGHTS_BY_NAME


@torch.inference_mode()
def main() -> None:
    cv2.setNumThreads(1)
    codec = SteppeRGBAVAE(TEACHER).model.rgb
    flux = Flux2VAE(
        str(WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory), dtype=torch.bfloat16
    )
    models = {
        name: restore(run(name) / "final.safetensors") for name in ("q012warmflow", "production")
    }
    sources = (ROOT / "inputs.txt").read_text().splitlines()[:128]
    shapes = [
        (512, 512),
        (384, 1536),
        (1280, 704),
        (896, 1600),
        (1536, 1024),
        (1280, 2048),
        (2048, 1152),
        (2048, 2048),
    ]
    zero = torch.zeros(1, device="cuda")
    rows = []
    for i, path in enumerate(sources):
        h, w = shapes[i % len(shapes)]
        image = cv2.imread(path)
        height, width = image.shape[:2]
        scale = min(height / h, width / w)
        ch, cw = round(h * scale), round(w * scale)
        y, x = (height - ch) // 2, (width - cw) // 2
        crop = cv2.resize(
            image[y : y + ch, x : x + cw],
            (w, h),
            interpolation=cv2.INTER_AREA if scale >= 1 else cv2.INTER_CUBIC,
        )
        target = (
            torch.tensor(crop[:, :, ::-1].copy(), device="cuda").permute(2, 0, 1)[None].float()
            / 255
        )
        source = flux.encode(target)[:, :, 0]
        predictions = {"native": flux.decode(source[:, :, None])}
        for name, (model, stats) in models.items():
            base = align(source, stats)
            residual = sample(
                model, source, base, torch.zeros_like(base), zero, zero.bool(), zero + 1, calls=2
            )
            raw = (base + residual * stats["std"]) * stats["scale"] + stats["center"]
            predictions[name] = codec.decode(raw[:, :, None])
        rows.append(
            dict(
                shape=f"{h}x{w}",
                **{
                    name: float(-10 * torch.log10((pred.clamp(0, 1) - target).square().mean()))
                    for name, pred in predictions.items()
                },
            )
        )
    result = {}
    for shape in ["all"] + sorted({r["shape"] for r in rows}):
        result[shape] = {
            key: float(np.mean([r[key] for r in rows if shape == "all" or r["shape"] == shape]))
            for key in predictions
        }
    write_json(
        ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_flux_v1" / "production_shapes.json",
        dict(means=result, rows=rows),
    )
    print(result)


if __name__ == "__main__":
    main()
