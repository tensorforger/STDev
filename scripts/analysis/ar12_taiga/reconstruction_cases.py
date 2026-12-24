"""Inspect persistent image-level regressions using the selected RGB bytes and a native replay."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm import DIGEST, QUALITY_BATCH_SIZE, reference
from image_outcomes import DATASETS, ROOT, scores, unique
from seed_variation import read_predictions
from verify_release import read

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
AXIS = BENCHMARK_DATA_DIRECTORY / DATASETS["axis"]
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
SIDE = 192


def measure(image: np.ndarray, target: np.ndarray) -> dict:
    """Summarize byte-scale errors on matching [1024,1024,3] images and nonoverlapping 32² means."""
    delta = image.astype(np.float64) - target
    block = delta.reshape(32, 32, 32, 32, 3).mean((1, 3))
    squared = np.square(delta)
    cells = squared.reshape(32, 32, 32, 32, 3).mean((1, 3, 4))
    frame = delta.mean((0, 1))
    return dict(
        psnr=float(-10 * np.log10(squared.mean() / 255**2)),
        mse=float(squared.mean()),
        rms=float(np.sqrt(squared.mean())),
        mae=float(np.abs(delta).mean()),
        block_mse=float(np.square(block).mean()),
        constant_mse=float(np.square(frame).mean()),
        bias=frame.tolist(),
        peak=float(cells.max() ** 0.5),
    )


def worst(candidate: np.ndarray, stock: np.ndarray, target: np.ndarray) -> tuple[int, int]:
    """Center the crop on the largest increase in 32×32 MSE between two [H,W,3] RGB arrays."""

    def error(image: np.ndarray) -> np.ndarray:
        """Return [32,32] block means of squared level errors for a 1024² byte RGB image."""
        return (
            np.square(image.astype(np.float32) - target).reshape(32, 32, 32, 32, 3).mean((1, 3, 4))
        )

    y, x = divmod(int((error(candidate) - error(stock)).argmax()), 32)
    return tuple(max(0, min(v * 32 + 16 - SIDE // 2, 1024 - SIDE)) for v in (x, y))


def strip(name: str, images: dict[str, np.ndarray], x: int, y: int, metrics: dict) -> np.ndarray:
    """Compose one [H,W,3] BGR inspection row with 1:1 crops and an overview."""
    gap = 8
    top = 58
    row = np.full((top + SIDE + gap, 6 * (SIDE + gap) + gap, 3), 252, dtype=np.uint8)

    def text(label: str, u: int, v: int, scale: float = 0.46) -> None:
        cv2.putText(
            row, label, (u, v), cv2.FONT_HERSHEY_SIMPLEX, scale, (46, 60, 33), 1, cv2.LINE_AA
        )

    crops = {key: value[y : y + SIDE, x : x + SIDE] for key, value in images.items()}
    target = crops["target"]
    zoom = cv2.resize(images["target"], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    cv2.rectangle(
        zoom,
        (round(x * SIDE / 1024), round(y * SIDE / 1024)),
        (round((x + SIDE) * SIDE / 1024), round((y + SIDE) * SIDE / 1024)),
        (242, 192, 36),
        1,
    )
    change = np.abs(crops["medium"].astype(np.int16) - target) * 8
    text(
        f"{name}    |    crop x {x}, y {y}    |    Full-image PSNR (dB)    |    Axis v1 1k    |    Seed 917",
        gap,
        18,
        0.49,
    )
    items = [("Overview", zoom), ("Original", target)]
    for label in ("stock", "high", "medium"):
        items.append((f"{label.title()}    {metrics[label]['psnr']:.2f}", crops[label]))
    items.append(("Medium error x8", change.clip(0, 255).astype(np.uint8)))
    for index, (title, pixels) in enumerate(items):
        left = gap + index * (SIDE + gap)
        text(title, left, top - 9)
        row[top : top + SIDE, left : left + SIDE] = pixels[:, :, ::-1]
    return row


def cases(source: str, records: dict, db: dict[str, np.ndarray]) -> dict[int, list[str]]:
    """Collect all repeated dB losses and the worst examples for each perceptual metric."""
    output = {}
    for effort in ("high", "medium"):
        losses = np.flatnonzero((db[effort] - db["stock"] < -1).all(axis=0))
        assert len(losses) == records[effort]["all_images"]["persistent"]
        for i in losses:
            output.setdefault(int(i), []).append(effort + "_persistent")
    for effort in ("high", "medium"):
        for case in records[effort]["cases"]:
            if case["rank"] == 1:
                output.setdefault(case["index"], []).append(effort + "_" + case["metric"])
    return output


@torch.inference_mode()
def inspect(source: str, screen: bool) -> None:
    """Verify output identities against the per-image scores before comparing the crops."""
    folder = ROOT / AXIS.name
    reports = read("outcomes")
    selected = {
        e: unique(reports, source=source, effort=e, dataset="axis") for e in ("high", "medium")
    }
    target = np.load(AXIS / "rgb.npy", mmap_mode="r")
    if hashlib.sha256(target).hexdigest() != DIGEST:
        raise ValueError("Axis changed")
    paths = json.loads((AXIS / "manifest.json").read_bytes())["source_paths"]
    baseline = source + "_stock_917"
    stock = scores(folder, baseline, True)
    psnr = {"stock": stock["psnr"]}
    replicas = {}
    for effort, record in selected.items():
        names = record["draws"]
        psnr[effort] = np.stack([scores(folder, name, False)["psnr"] for name in names])
        metadata = json.loads((folder / (names[0] + ".json")).read_bytes())
        assert record["sha256"] == metadata["sha256"] and metadata["seed"] == 917
        replicas[effort] = read_predictions(folder, metadata)[0]
    indices = cases(source, selected, psnr)
    codes = torch.from_numpy(np.load(AXIS / f"{source}.npy", mmap_mode="c"))
    if not screen:
        _, decode, _ = reference(source + "_stock")
    records = []
    sheets = {"persistent": [], "extremes": []}
    for index, reasons in indices.items():
        images = dict(target=target[index])
        if not screen:
            start = index // QUALITY_BATCH_SIZE * QUALITY_BATCH_SIZE
            batch = decode(codes[start : start + QUALITY_BATCH_SIZE].cuda())
            images["stock"] = (
                batch[index - start]
                .float()
                .clamp(0, 1)
                .mul(255)
                .round()
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            del batch
        images.update({key: value[index] for key, value in replicas.items()})
        metrics = {
            key: measure(image, target[index]) for key, image in images.items() if key != "target"
        }
        for key, values in metrics.items():
            reference_db = psnr[key][index] if key == "stock" else psnr[key][0, index]
            if abs(reference_db - values["psnr"]) > 1e-5:
                raise ValueError((key, index, reference_db, values["psnr"]))
        if screen:
            print(
                index,
                paths[index],
                reasons,
                round(float(psnr["stock"][index]), 2),
                round(metrics["medium"]["psnr"], 2),
                round(metrics["medium"]["rms"], 3),
                flush=True,
            )
            continue
        group = "persistent" if any(r.endswith("_persistent") for r in reasons) else "extremes"
        x, y = worst(images["medium"], images["stock"], images["target"])
        sheets[group].append(
            strip(
                f"{source.upper()}    {index:04d}    {paths[index].split('/')[-1]}",
                images,
                x,
                y,
                metrics,
            )
        )
        records.append(
            dict(
                index=index,
                name=paths[index],
                reasons=reasons,
                group=group,
                x=x,
                y=y,
                scores=metrics,
                hashes={
                    k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                    for k, v in images.items()
                },
            )
        )
    if screen:
        return
    record = dict(
        source=source,
        seed=917,
        reference=baseline,
        files={k: v["sha256"] for k, v in selected.items()},
        rows=records,
    )
    file = PHASE / f"reconstruction_cases_{source}.json"
    if file.exists() and json.loads(file.read_bytes()) != record:
        raise ValueError("Preserve the original reconstructions")
    file.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    for group, items in sheets.items():
        if not items:
            continue
        out = OUTPUT / f"taiga_{source}_{group}.png"
        if not cv2.imwrite(str(out), np.concatenate(items)):
            raise OSError(out)
        print(out, len(items), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    inspect(args.source, args.screen)
