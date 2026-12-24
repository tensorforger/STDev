"""Revisit six H3 translator stress photos with clean means and ground-truth pixels."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor

from stdev.comfy_nodes.flux_2.sampling import unpatchify_latents
from stdev.comfy_nodes.h3_image.sampling import (
    DistilledTranslateSettings,
    translate_latents_single_step,
)
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, SOURCES_DIRECTORY
from stdev.pipelines.flux2.model import ModelConfig
from stdev.pipelines.h3_translator.distill.student import H3StudentTransformer
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.weights import WEIGHTS_BY_NAME, weight_path

sys.path.insert(0, str(Path(__file__).parent))
from generated_check import EFFORTS, PHASE, difference, digest, models, rgb_delta

PHOTOS = ("human_014", "human_073", "human_046", "night&neon_051", "robotics_047", "vehicles_084")
LANDMARKS = {
    "human_014": {
        "forehead": (0.650, 0.372),
        "eyes": (0.651, 0.396),
        "wrist": (0.494, 0.596),
        "buckle": (0.502, 0.679),
        "bag": (0.620, 0.727),
    },
    "human_073": {"cheek": (0.415, 0.301), "eye": (0.418, 0.245)},
}
ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "photo_spots"
PILOT = {"h3": [106, 112, 172], "flux": [115, 105, 179]}
LABELS = dict(
    original="Target", stock="Stock", translator="Steppe 1", high="High", medium="Medium", low="Low"
)


def resized(identifier: str, megapixels: int) -> tuple[Tensor, dict]:
    """Load an evaluation-only photograph as [1,3,H,W] FP32 RGB on [0,1] at the historical size."""
    (file,) = (SOURCES_DIRECTORY / "axis-v1_1k").glob(f"*/{identifier}.jpg")
    with Image.open(file) as original:
        image = original.convert("RGB")
        scale = (megapixels * 1e6 / (image.width * image.height)) ** 0.5
        size = tuple(max(256, round(side * scale / 16) * 16) for side in image.size)
        rgb = np.array(image.resize(size, Image.Resampling.LANCZOS))
    info = dict(
        name=identifier,
        megapixels=megapixels,
        width=size[0],
        height=size[1],
        input_sha256=digest(file),
        rgb_sha256=hashlib.sha256(rgb).hexdigest(),
    )
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255, info


class EarlierDecoder:
    """Reproduce the earlier single-step H3 comparison using repository sampling and BFL Small."""

    def __init__(self, device: str) -> None:
        path = weight_path("steppe_h3_to_flux_1step")
        directory = WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory
        with safe_open(path, framework="pt") as archive:
            config = ModelConfig(**json.loads(archive.metadata()["steppe.model_config"]))
        state = load_file(path)
        model = H3StudentTransformer(config, tuple(state["residual_mean"].flatten().tolist()))
        model.load_state_dict(state, assign=True)
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = torch.device(device)
        self.settings = DistilledTranslateSettings(guidance=1.0, hff=0.9, noise_scale=1.0, seed=4)
        self.render = Flux2VAE(str(directory), device=self.device, dtype=torch.bfloat16)
        del self.render.model.encoder
        self.render.eval().requires_grad_(False)
        torch.nn.utils.convert_conv2d_weight_memory_format(self.render.model, torch.channels_last)
        self.metadata = dict(
            student=digest(path),
            renderer=digest(directory / "diffusion_pytorch_model.safetensors"),
            **vars(self.settings),
        )

    def __call__(self, means: Tensor) -> Tensor:
        """Normalized H3 [1,24,h,w] means to FLUX.2 Small [1,3,16h,16w] unit RGB."""
        packed = translate_latents_single_step(
            self.model, means, self.settings, self.device, lambda: None
        )
        codes = unpatchify_latents(packed).to(self.device)
        return self.render.decode(codes.unsqueeze(2)).clamp(0, 1)


def sheet(images: dict[str, Tensor], path: Path, marks: dict, side: int) -> None:
    """Save aligned crops of [1,3,H,W] unit RGB tensors and their source pixel coordinates."""
    if not marks:
        return
    header, label = 30, 120
    height, width = images["original"].shape[-2:]
    output = np.full((header + len(marks) * side, label + side * len(images), 3), 250, np.uint8)

    def text(value: str, x: int, y: int) -> None:
        cv2.putText(
            output, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (29, 32, 37), 1, cv2.LINE_AA
        )

    for column, name in enumerate(images):
        text(LABELS[name], label + column * side + 4, 19)
    for row, (caption, (x, y)) in enumerate(marks.items()):
        left = max(0, min(width - side, x - side // 2))
        top = max(0, min(height - side, y - side // 2))
        start = header + row * side
        text(caption, 5, start + side // 2 - 3)
        text(f"{x}, {y}", 5, start + side // 2 + 16)
        for column, rgb in enumerate(images.values()):
            patch = rgb[0, :, top : top + side, left : left + side]
            pixels = patch.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
            u = label + column * side
            output[start : start + side, u : u + side] = pixels[:, :, ::-1]
    if not cv2.imwrite(str(path), output):
        raise OSError(path)


def compare(original: Tensor, decoded: Tensor) -> dict:
    """Compare clipped unit [1,3,H,W] RGB at the same pixel coordinates."""
    if decoded.shape != original.shape or not decoded.isfinite().all():
        raise ValueError(decoded.shape)
    metrics = difference(original, decoded)
    metrics["psnr"] = 20 * math.log10(255 / metrics["rms"])
    return metrics


def inspect(
    name: str,
    megapixels: int,
    decoders: dict,
    earlier: EarlierDecoder | None,
    target: Path,
    check_tiles: bool,
) -> dict:
    """Use one native mean for every decoder and the same texture seed for full and tiled rendering."""
    stock = decoders["stock"]
    input_rgb, info = resized(name, megapixels)
    pixels = input_rgb.to(stock.device)
    codes = stock.encode(pixels)
    images = dict(original=pixels, stock=stock.decode(codes).clamp(0, 1))
    if earlier:
        images["translator"] = earlier(codes[:, :, 0])
    tile_error = {}
    for level in EFFORTS:
        decoder = decoders[level]
        images[level] = decoder.decode(codes, seed=917).clamp(0, 1)
        if check_tiles:
            tiled = decoder.decode(codes, core=512, seed=917).clamp(0, 1)
            tile_error[level] = rgb_delta((tiled - images[level]) * 255)
    scores = {k: compare(pixels, v) for k, v in images.items() if k != "original"}
    marks = {k: (v["flat"]["x"], v["flat"]["y"]) for k, v in scores.items() if v["flat"]}
    fact = f"{name}_{megapixels}mp"
    sheet(images, target / f"{fact}_max.png", marks, 160)
    features = {
        k: (int(x * info["width"]), int(y * info["height"]))
        for k, (x, y) in LANDMARKS.get(name, {}).items()
    }
    sheet(images, target / f"{fact}_details.png", features, 224 if megapixels == 4 else 160)
    print(
        fact,
        tuple(pixels.shape[-2:]),
        {k: round(v["psnr"], 3) for k, v in scores.items()},
        flush=True,
    )
    return dict(**info, scores=scores, tile_error=tile_error, landmarks=features)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=tuple(PILOT))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--mask-partial", action="store_true")
    parser.add_argument("--count", type=int, default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    selected = not args.preview
    device = "cuda" if selected else "cpu"
    source = args.source
    stage = "selected" if selected else "preview"
    if args.mask_partial:
        stage = "masked"
    target = ROOT / stage / source
    target.mkdir(exist_ok=True, parents=True)
    decoders, weights = models(
        source, device, None if selected else PILOT[source], mask_partial=args.mask_partial
    )
    earlier = EarlierDecoder(device) if source == "h3" else None
    if earlier:
        weights["translator"] = earlier.metadata
    rows = [
        inspect(name, area, decoders, earlier, target, selected)
        for name in (PHOTOS if selected else PHOTOS[: args.count])
        for area in (1, 4)
    ]
    report = dict(
        source=source,
        stage=stage,
        weights=weights,
        seed=917,
        hff=None,
        rows=rows,
        full_vs_tiles=512 if selected else None,
        device=device,
    )
    file = PHASE / f"photo_spots_{stage}_{source}.json"
    if args.mask_partial:
        report["mask_partial"] = True
        original = PHASE / f"photo_spots_selected_{source}.json"
        if original.exists():
            baseline = json.loads(original.read_bytes())
            if baseline["weights"] != report["weights"]:
                raise ValueError("Use the same packages as in the original study")
            for before, after in zip(baseline["rows"], rows, strict=True):
                if before["rgb_sha256"] != after["rgb_sha256"]:
                    raise ValueError("Source image changed")
                for name in before["scores"]:
                    if name in ("high", "medium") and (after["width"] % 64 or after["height"] % 64):
                        continue
                    if not math.isclose(
                        before["scores"][name]["psnr"], after["scores"][name]["psnr"], abs_tol=1e-5
                    ):
                        raise ValueError((after["name"], after["megapixels"], name))
    file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
