"""Use the released KVAE decoder to measure sensitivity to two complementary sets of channels."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from edge_response import measure
from noise import model_for
from seams import gradient_profile, phase_profile, summarize
from teacher_subspace import DESTINATION, EVALUATION, load_images, write_json

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "subspace_decode"
FIGURE = DEV_DIRECTORY / "ar09_vae" / "images" / "kvae-subspaces.png"
TITLES = {
    "clean": "All 32",
    "noise_start": "First 16 noise",
    "noise_end": "Last 16 noise",
    "only_start": "First 16 only",
    "only_end": "Last 16 only",
    "swap_end": "Last 16 swapped",
}


def describe(images: torch.Tensor, reference: torch.Tensor, output: torch.Tensor) -> dict:
    """CPU fp32 RGB source, clean decode and modified decode, each [32,3,256,256] on [0,1]."""
    delta = output - reference
    change = delta.square().mean((1, 2, 3))
    error = (output - images).square().mean((1, 2, 3))
    records = dict(
        psnr=(-10 * error.log10()).tolist(),
        response=(-10 * change.clamp_min(1e-12).log10()).tolist(),
        rms=change.sqrt().mul(255).tolist(),
        pooled_rms=float(change.mean().sqrt() * 255),
    )
    if change.any():
        profiles = summarize(gradient_profile(delta, 8), phase_profile(delta, 8))
        records.update(boundary=profiles["ratio"], phases=profiles["max_min"])
        batches = [v.movedim(1, -1).mul(255).numpy() for v in (images, reference, output)]
        measured = [measure(*case) for case in zip(*batches, strict=True)]
        records["edges"] = {key: [row[key] for row in measured] for key in measured[0]}
    return records


def grid(outputs: dict[str, torch.Tensor], indices: list[int]) -> None:
    """Show six selected rows from CPU float32 [32,3,256,256] RGB on [0,1], sorted by source order."""
    examples = (1, 5, 10, 15, 20, 27)
    width = 266
    height = 278
    canvas = Image.new("RGB", (95 + width * len(TITLES), 160 + len(examples) * height), "#112132")
    draw = ImageDraw.Draw(canvas)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    text = ImageFont.truetype("DejaVuSans.ttf", 19)
    draw.text((22, 18), "Which channel directions does the KVAE decoder use?", font=bold)
    draw.text(
        (22, 65),
        "Channels ordered by linear predictability from an 8×8 RGB tile. Noise columns show 128 + 8 × change. Other columns show the decode.",
        font=text,
    )
    draw.text(
        (22, 93),
        "Noise std is 10% per whitened direction. Missing directions are set to the training mean. Swaps use the preceding photo.",
        font=text,
    )
    for column, (key, title) in enumerate(TITLES.items()):
        x = 95 + width * column
        draw.text((x + 128, 139), title, anchor="mm", font=text)
        values = outputs[key]
        if key.startswith("noise"):
            values = 128 / 255 + 8 * (values - outputs["clean"])
        for i, index in enumerate(examples):
            y = 159 + i * height
            if column == 0:
                draw.text((46, y + 128), str(indices[index]), anchor="mm", font=text)
            array = values[index].mul(255).round().clamp(0, 255).byte().movedim(0, -1)
            canvas.paste(Image.fromarray(array.numpy()), (x, y))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(FIGURE)


@torch.inference_mode()
def main() -> None:
    data = torch.load(EVALUATION, weights_only=True, map_location="cpu")
    calibration = torch.load(DESTINATION, weights_only=True, map_location="cpu")
    mask = data["held"]
    assert np.asarray(data["rows"])[~mask.numpy()].tolist() == calibration["rows"]
    indices = np.asarray(data["rows"])[mask.numpy()].tolist()
    images = load_images("4klsdb", 162, 256)[1:-1][mask]
    means = data["raw"][mask].movedim(1, -1).double()
    offset = calibration["center"].double()
    change = calibration["pixels"].double()
    inverse = torch.linalg.inv(change)
    transformed = (means - offset) @ change
    torch.testing.assert_close(transformed @ inverse + offset, means, atol=1e-10, rtol=0)
    teacher = model_for("kvae", "cpu").model.eval().to(memory_format=torch.channels_last)
    del teacher.encoder
    noise = 0.1 * torch.randn(32, 32, 32, 16, generator=torch.Generator().manual_seed(798))
    left, right = transformed.chunk(2, dim=-1)
    zero = torch.zeros_like(left)
    experiments = {
        "clean": (left, right),
        "noise_start": (left + noise, right),
        "noise_end": (left, right + noise),
        "only_start": (left, zero),
        "only_end": (zero, right),
        "swap_end": (left, right.roll(1, 0)),
        "both_noise": (
            left + noise,
            right + 0.1 * torch.randn(noise.shape, generator=torch.Generator().manual_seed(799)),
        ),
    }
    results = {}
    outputs = {}
    OUT.mkdir(exist_ok=True, parents=True)
    for key, parts in experiments.items():
        path = OUT / f"{key}.pt"
        latents = (torch.cat(parts, dim=-1) @ inverse + offset).float().movedim(-1, 1)
        if key == "clean":
            assert torch.equal(latents, data["raw"][mask])
        if path.exists():
            saved = torch.load(path, weights_only=True, map_location="cpu")
            assert saved["indices"] == indices and torch.equal(saved["latents"], latents)
            result = saved["result"]
        else:
            result = torch.cat([teacher.decode(batch) for batch in latents.split(4)])
            result = result.mul(0.5).add(0.5).clamp(0, 1)
            torch.save(dict(indices=indices, latents=latents, result=result), path)
        assert result.shape == images.shape and result.isfinite().all()
        outputs[key] = result
        record = describe(images, outputs["clean"], result)
        record["raw_rms"] = float((latents - data["raw"][mask]).square().mean().sqrt())
        results[key] = record
        print(
            key,
            round(np.mean(record["psnr"]), 3),
            round(record["pooled_rms"], 4),
            round(np.mean(record.get("edges", {}).get("fraction", [0])), 5),
            round(record["raw_rms"], 5),
            flush=True,
        )
    write_json(OUT / "scores.json", dict(indices=indices, results=results))
    assert json.loads((OUT / "scores.json").read_text())["indices"] == indices
    grid(outputs, indices)
    print(FIGURE)


if __name__ == "__main__":
    main()
