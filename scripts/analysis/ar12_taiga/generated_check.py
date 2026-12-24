"""Compare all three Taiga efforts and native decode on direct text-to-image outputs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.minimax_h3_image_vae import MiniMaxH3ImageVAE
from stdev.vaes.taiga import TaigaDecoder, decoder_name
from stdev.weights import weight_path

sys.path.insert(0, str(Path(__file__).parent))
from generated_inputs import ROOT, SUITE, Scene, completed, path

EFFORTS = ("high", "medium", "low")
SOURCES = ("flux", "h3")
STAGES = ("preview", "selected")
PHASE = RESEARCH_DIRECTORY / "ar12_taiga"


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(pixels: Tensor, directory: Path, name: str) -> str:
    """Save one nominal unit RGB [1,3,H,W] image as a lossless byte PNG and return its digest."""
    if not torch.isfinite(pixels).all() or pixels.shape[:2] != (1, 3):
        raise ValueError(name)
    data = pixels[0].clamp(0, 1).mul(255).round().byte().movedim(0, 2).cpu().numpy()
    file = directory / (name + ".png")
    if not cv2.imwrite(str(file), data[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(file)
    return digest(file)


def rgb_delta(delta: Tensor) -> dict:
    """Summarize differences of two clipped RGB [1,3,H,W] images, given delta in byte levels."""
    rms = delta.square().mean().sqrt()
    return dict(
        mae=float(delta.abs().mean()),
        rms=float(rms),
        bias=float(delta.mean((2, 3)).abs().mean()),
        low_frequency_rms=float(functional.avg_pool2d(delta, 32).square().mean().sqrt()),
    )


def peak(score: Tensor) -> dict:
    """Locate a maximum in an H×W score map, 16-pixel cells sampled at stride 8."""
    index = int(score.argmax())
    return dict(
        x=8 * (index % score.shape[1]) + 8,
        y=8 * (index // score.shape[1]) + 8,
        magnitude=float(score.max()),
    )


def difference(reference: Tensor, candidate: Tensor) -> dict:
    """Return review locations and global comparisons for clipped unit RGB [1,3,H,W] pairs.

    The chromatic score is the channel range of the 16×16 mean color difference after removing
    the surrounding 80×80 average. Limit flat-region candidates to cells with low reference RMS.
    """
    error = (candidate - reference) * 255
    cells = functional.avg_pool2d(error, 16, 8)
    local = cells - functional.avg_pool2d(cells, 9, 1, 4, count_include_pad=False)
    chroma = (local.amax(1) - local.amin(1))[0]
    value = reference * 255
    variance = (
        functional.avg_pool2d(value.square(), 16, 8) - functional.avg_pool2d(value, 16, 8).square()
    )
    flat = variance.mean(1)[0] < 6**2
    flat_map = chroma.masked_fill(~flat, 0)

    def texture(pixels: Tensor) -> float:
        """Horizontal RMS gradient of unit RGB [1,3,H,W]."""
        return float(pixels.diff(dim=-1).square().mean().sqrt())

    return dict(
        **rgb_delta(error),
        cell=peak(cells.abs().amax(1)[0]),
        chroma=peak(chroma),
        flat=peak(flat_map) if flat.any() else None,
        flat_fraction=float(flat.float().mean()),
        high_flat_fraction=float((flat_map[flat] > 12).float().mean()) if flat.any() else None,
        gradient_ratio=texture(candidate) / max(1.0e-6, texture(reference)),
    )


def models(
    source: str, device: str, runs: list[int] | None, *, mask_partial: bool = False
) -> tuple[dict, dict]:
    """Bind every final result to the exact file digest, with optional exploratory packages."""
    stock_path = weight_path("h3_vae" if source == "h3" else "flux2_vae").parent
    stock_type = MiniMaxH3ImageVAE if source == "h3" else Flux2VAE
    stock = stock_type(str(stock_path), device=torch.device(device), dtype=torch.bfloat16)
    stock.requires_grad_(False).eval()
    if source == "flux":
        torch.nn.utils.convert_conv2d_weight_memory_format(stock.model, torch.channels_last)
    decoders = {"stock": stock}
    weights = {"stock": dict(sha256=digest(stock_path / "diffusion_pytorch_model.safetensors"))}
    for i, level in enumerate(EFFORTS):
        folder = (
            EXPORTS_DIRECTORY
            if not runs
            else ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "packages" / f"run_{runs[i]:04d}"
        )
        filename = folder / decoder_name(source, level)
        sha = digest(filename)
        if not runs:
            artifacts = json.loads((PHASE / "artifacts.json").read_text())
            (match,) = [
                a for a in artifacts if a["kind"] == "decoder" and a["filename"] == filename.name
            ]
            if match["sha256"] != sha:
                raise ValueError(filename)
        decoder = TaigaDecoder.from_effort(
            source, level, device=device, folder=folder, mask_partial=mask_partial
        )
        if runs and decoder.metadata["run"] != f"run_{runs[i]:04d}":
            raise ValueError(filename)
        decoders[level] = decoder if runs else decoder.accelerated()
        weights[level] = dict(
            sha256=sha,
            **{k: decoder.metadata[k] for k in ("network", "run", "checkpoint", "steps")},
        )
        if not runs:
            selection = json.loads((PHASE / "status.json").read_text())["selections"][source][level]
            (evaluation,) = [
                item
                for item in json.loads((PHASE / "results.json").read_text())
                if item["key"] == selection
            ]
            if not evaluation.get("optimized") or evaluation["name"] != decoder.metadata["run"]:
                raise ValueError(selection)
            weights[level]["capture"] = dict(
                optimized=True,
                fused_context=bool(evaluation.get("fused_context")),
                fused_rgb=bool(evaluation.get("fused_rgb")),
            )
    return decoders, weights


@torch.inference_mode()
def check(
    scene: Scene,
    source: str,
    index: int,
    decoders: dict,
    weights: dict,
    stage: str,
    repeat: bool,
    tiles: bool,
    *,
    masked: bool = False,
) -> dict:
    """Compare an identical generator draw and a native mean control on each branch."""
    directory = ROOT / ("masked" if masked else stage) / source / scene.name
    directory.mkdir(exist_ok=True, parents=True)
    stock = decoders["stock"]
    device = stock.device
    trial = completed(source, scene)
    if not trial:
        raise ValueError("Sample this scene first")
    settings = dict(
        trial=trial,
        weights=weights,
        stage=stage,
        device=str(device),
        repeat=repeat,
        tiles=tiles,
        seed=917 + index,
        second_seed=6129 + index,
    )
    if masked:
        settings["mask_partial"] = True
    out = directory / "review.json"
    if out.exists():
        current = json.loads(out.read_text())
        if current["settings"] != settings:
            raise ValueError("Inconsistent previous test at " + str(out))
        if all(digest(directory / (k + ".png")) == v for k, v in current["files"].items()):
            return current
    tensors = load_file(path(source, scene), device=str(device))
    generated = tensors["codes"]
    files = {}
    full = stock.decode(generated.unsqueeze(2))
    if full.shape != (1, 3, scene.height, scene.width):
        raise ValueError((full.shape, scene.name))
    original = full.clamp(0, 1)
    files["stock"] = save(original, directory, "stock")
    native = stock.encode(original)
    projected = native.squeeze(2)
    restored = stock.decode(native).clamp(0, 1)
    files["stock_mean"] = save(restored, directory, "stock_mean")
    result = dict(
        settings=settings,
        files=files,
        latent_rms=float(generated.square().mean().sqrt()),
        reprojection_rms=float((projected - generated).square().mean().sqrt()),
        stock_roundtrip=difference(original, restored),
        efforts={},
    )
    if "raw" in tensors:
        raw = tensors["raw"]
        pixels = (
            stock.model.decode(raw.to(torch.bfloat16), return_dict=False)[0]
            .float()
            .mul(0.5)
            .add(0.5)
            .clamp(0, 1)
        )
        result["raw_pipeline"] = difference(original, pixels)
        normalized = decoders["high"].normalize(raw)
        result["raw_input_rms"] = float((normalized - generated).square().mean().sqrt())
    for level in EFFORTS:
        decoder = decoders[level]
        decode = (
            decoder.capture(generated, **weights[level]["capture"])
            if stage == "selected"
            else decoder.decode
        )
        direct = decode(generated, seed=settings["seed"]).clamp(0, 1)
        clean = decode(projected, seed=settings["seed"]).clamp(0, 1)
        files[level] = save(direct, directory, level)
        files[level + "_mean"] = save(clean, directory, level + "_mean")
        diff = difference(original, direct)
        report = dict(
            direct=diff,
            control=difference(restored, clean),
            reprojection=difference(direct, clean),
            change=rgb_delta(255 * ((direct - original) - (clean - restored))),
        )
        if stage == "selected" and "raw" in tensors:
            actual = decoder.normalize(tensors["raw"])
            torch.testing.assert_close(actual, normalized, rtol=0, atol=0)
            pipeline = decode(actual, seed=settings["seed"]).clamp(0, 1)
            report["raw_pipeline"] = difference(direct, pipeline)
            report["raw_vs_native"] = difference(pixels, pipeline)
            del pipeline
        if repeat and decoder.metadata["network"].get("noise", 0):
            again = decode(generated, seed=settings["second_seed"]).clamp(0, 1)
            files[level + "_repeat"] = save(again, directory, level + "_repeat")
            report["repeat"] = difference(direct, again)
        del decode
        if tiles:
            eager = decoder.decode(generated, seed=settings["seed"]).clamp(0, 1)
            report["uncaptured"] = difference(direct, eager)
            tiled = decoder.decode(generated, seed=settings["seed"], core=512).clamp(0, 1)
            report["tiled"] = difference(eager, tiled)
            report["tile_max"] = float((eager - tiled).abs().amax() * 255)
        result["efforts"][level] = report
        print(source, scene.name, level, round(diff["bias"], 3), diff["flat"], flush=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--trials", type=int, nargs=3, metavar=("HIGH", "MEDIUM", "LOW"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=len(SUITE))
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= len(SUITE):
        parser.error("Choose a non-empty subset")
    if not args.trials and args.device != "cuda":
        parser.error("Use the dedicated GPU for the final visual check")
    source = args.source
    models_ready, weights = models(source, args.device, args.trials)
    stage = "preview" if args.trials else "selected"
    for i in range(args.start, args.stop):
        tiles = not args.trials and (i == 0 or i >= 12)
        check(
            SUITE[i], source, i, models_ready, weights, stage, repeat=not args.trials, tiles=tiles
        )


if __name__ == "__main__":
    main()
