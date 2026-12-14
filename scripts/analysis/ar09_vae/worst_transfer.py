"""Independently score saved worst-case inputs on their source and held-out VAEs."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from noise import decode, encode
from worst_case import (
    BASE,
    FREE,
    LIMIT,
    MODELS,
    PHOTOS,
    SEED,
    TASKS,
    as_bytes,
    load,
    read_image,
    stimuli,
    store_image,
)

CONTROLS = (
    "uniform",
    "binary",
    "repeat8",
    "clean_portrait",
    "portrait",
    "clean_circuit",
    "circuit",
)


def permute_pixels(
    image: torch.Tensor, reference: torch.Tensor | None, seed: int, limit: int = LIMIT
) -> torch.Tensor:
    """Shuffle RGB triples of a uint8 [3,H,W] image or displacements from a same-size photo."""
    source = image.short().flatten(1)
    if reference is None:
        clean = torch.zeros_like(source)
        codes = np.zeros(clean.shape[1], dtype=np.int64)
    else:
        clean = reference.short().flatten(1)
        lower = (limit - clean).clamp_min(0)
        upper = (clean - (255 - limit)).clamp_min(0)
        radix = 2 * limit + 1
        scale = torch.tensor([1, radix, radix**2])[:, None]
        codes = ((lower - upper + limit) * scale).sum(0).numpy()
    rng = np.random.default_rng(seed)
    random_order = rng.permutation(len(codes))
    sources = random_order[np.argsort(codes[random_order], kind="stable")]
    destinations = np.argsort(codes, kind="stable")
    assert np.array_equal(codes[sources], codes[destinations])
    delta = source - clean
    result = clean.clone()
    result[:, destinations] += delta[:, sources]
    assert result.min() >= 0 and result.max() <= 255
    assert (result - clean).long().square().sum() == delta.long().square().sum()
    return result.byte().reshape_as(image)


def read_candidates(
    root: Path, names: list[str]
) -> tuple[dict, dict[str, dict[str, torch.Tensor]]]:
    """Collect uint8 RGB inputs [3,H,W] from independently optimized PNGs and shared controls."""
    experiments = {}
    sources = {}
    for name in names:
        base = root / "sources" / name
        record = json.loads((base / "scores.json").read_text())
        assert record["model"] == name and record["limit"] == LIMIT
        if not experiments:
            controls = {key: as_bytes(data) for key, data in stimuli(record["size"]).items()}
            sources["control"] = {key: controls[key] for key in CONTROLS}
            hashes = {
                k: hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
                for k, value in controls.items()
            }
        assert record["initial_hashes"] == hashes
        if experiments:
            assert all(
                record[key] == experiments[names[0]][key] for key in ("steps", "size", "seed")
            )
        experiments[name] = record
        variants = {}
        for key in TASKS:
            x = read_image(base / f"{key}.png")
            y = read_image(base / f"{key}_output.png")
            assert x.shape == y.shape == (3, record["size"], record["size"])
            error = float((x.double() - y.double()).square().mean() / 255**2)
            result = record["results"][key]
            assert math.isclose(error, result["mse"], abs_tol=1.0e-12)
            assert abs(error - max(result["trace"])) < 2.0e-7
            if key in PHOTOS:
                assert (x.short() - controls[f"clean_{key}"].short()).abs().max() <= LIMIT
            if key == "repeat8":
                assert torch.equal(
                    x, x[:, :8, :8].repeat(1, record["size"] // 8, record["size"] // 8)
                )
            variants[key] = x
        assert record["free"] == max(FREE, key=lambda task: record["results"][task]["mse"])
        for pixels in (1, 8):
            variants[f"shift{pixels}"] = variants[record["free"]].roll((pixels, pixels), (1, 2))
        variants["shuffled"] = permute_pixels(variants[record["free"]], None, SEED + 1)
        tile = permute_pixels(variants["repeat8"][:, :8, :8], None, SEED + 2)
        repeats = record["size"] // 8
        variants["repeat8_shuffled"] = tile.repeat(1, repeats, repeats)
        for i, key in enumerate(PHOTOS):
            variants[f"{key}_shuffled"] = permute_pixels(
                variants[key], controls[f"clean_{key}"], SEED + 3 + i
            )
        sources[name] = variants
    return experiments, sources


def describe(image: torch.Tensor) -> dict:
    """Summarize uint8 RGB [3,H,W] with centered variance explained by a repeated 8×8 tile."""
    channels, height, width = image.shape
    x = image.double() / 255
    x = x - x.mean((1, 2), keepdim=True)
    total = x.square().mean().clamp_min(1.0e-15)
    tile = x.reshape(channels, height // 8, 8, width // 8, 8).mean((1, 3))
    energy = float(tile.square().mean() / total)
    assert 0 <= energy <= 1 + 1.0e-8
    return dict(
        period8_fraction=energy, saturated=float(((image == 0) | (image == 255)).double().mean())
    )


def errors(image: torch.Tensor, decoded: torch.Tensor) -> dict:
    """Per-pixel errors between uint8 RGB [3,H,W] inputs and reconstructions."""
    rgb = image.double() / 255
    reconstruction = decoded.double() / 255
    delta = rgb - reconstruction
    margin = delta.shape[-1] // 4
    mse = float(delta.square().mean())
    x = rgb - rgb.mean((1, 2), keepdim=True)
    y = reconstruction - reconstruction.mean((1, 2), keepdim=True)
    vx = float(x.square().mean())
    vy = float(y.square().mean())
    covariance = float((x * y).mean())
    shift = float(delta.mean((1, 2)).square().mean())
    assert abs(mse - (vx + vy + shift - 2 * covariance)) < 1e-10
    return dict(
        mse=mse,
        rms=255 * math.sqrt(mse),
        psnr=-10 * math.log10(max(mse, 1.0e-14)),
        mae=255 * float(delta.abs().mean()),
        core_mse=float(delta[:, margin:-margin, margin:-margin].square().mean()),
        input_variance=vx,
        output_variance=vy,
        offset_mse=shift,
        covariance=covariance,
        correlation=covariance / max(1.0e-15, math.sqrt(vx * vy)),
        chroma_fraction=1 - float(delta.mean(0).square().mean()) / max(1.0e-15, mse),
    )


@torch.inference_mode()
def evaluate(root: Path, names: list[str], target: str, device: str, batch: int) -> None:
    records, inputs = read_candidates(root, names)
    weights = load(target, device)
    predictions = root / "measurements" / target
    predictions.mkdir(exist_ok=True, parents=True)
    cases = [(source, key) for source in inputs for key in inputs[source]]
    scores = {name: {} for name in inputs}
    clean = {}
    for offset in range(0, len(cases), batch):
        labels = cases[offset : offset + batch]
        rgb = torch.stack([inputs[name][key] for name, key in labels]).to(
            device=device, memory_format=torch.channels_last
        )
        x = rgb.float() / 255
        output = as_bytes(decode(weights, encode(weights, x))).cpu()
        for (name, key), y in zip(labels, output, strict=True):
            original = inputs[name][key]
            result = {**errors(original, y), **describe(original)}
            if key.startswith("clean_"):
                clean[key.removeprefix("clean_")] = y
            photo = key.removesuffix("_shuffled")
            if photo in PHOTOS:
                baseline = inputs["control"][f"clean_{photo}"]
                change = errors(baseline, original)
                result["input_max"] = int((baseline.short() - original.short()).abs().max())
                result["input_rms"] = change["rms"]
                result["output_rms"] = errors(clean[photo], y)["rms"]
                result["source_mse"] = errors(baseline, y)["mse"]
            if name == target and key in TASKS:
                old = records[name]["results"][key]["mse"]
                result["search_mse"] = old
                result["replay_delta"] = result["mse"] - old
            scores[name][key] = result
            store_image(predictions / f"{name}_{key}.png", y)
    replay = max(abs(row.get("replay_delta", 0)) for row in scores[target].values())
    path = predictions / "scores.json"
    path.write_text(
        json.dumps(
            dict(target=target, device=device, batch=batch, scores=scores),
            indent=2,
            allow_nan=False,
        )
    )
    free = records[target]["free"]
    print(
        target,
        "free",
        free,
        "max replay change",
        f"{replay:.8g}",
        "PSNR",
        *[round(scores[target][k]["psnr"], 3) for k in (free, "repeat8", *PHOTOS)],
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("targets", nargs="+", choices=MODELS)
    parser.add_argument("--sources", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tag", default="rgb256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    assert set(args.targets) <= set(args.sources) and args.tag.replace("_", "").isalnum()
    for target in args.targets:
        evaluate(BASE / args.tag, list(args.sources), target, args.device, args.batch)


if __name__ == "__main__":
    main()
