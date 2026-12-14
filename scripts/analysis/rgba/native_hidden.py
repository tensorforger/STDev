"""Restore real source RGB under exactly transparent pixels in held-out native-detail views."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
from cache_ar10 import INDEX, decode
from probe import vae_for
from transparent import TEST, zones

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "native_hidden"
GROUPS = ("text", "art", "cutout", "soft", "fur", "aim_portrait", "aim_transparent")


def restore(row: dict, view: np.ndarray) -> np.ndarray:
    """Return original [256,256,4] uint8 pixels wherever the frozen source has zero coverage."""
    info = row["views"][1]
    assert info["scale"] == 1
    stored = (INDEX / row["file"]).read_bytes()
    assert hashlib.sha256(stored).hexdigest() == row["rgb_sha"]
    image = decode(stored, cv2.IMREAD_COLOR)[:, :, ::-1]
    top = row["bbox"][1] + info["offset"][0]
    left = row["bbox"][0] + info["offset"][1]
    output = view.copy()
    dst_y, dst_x = max(0, -top), max(0, -left)
    source = image[max(0, top) : top + 256, max(0, left) : left + 256]
    inside = output[dst_y : dst_y + source.shape[0], dst_x : dst_x + source.shape[1]]
    hidden = inside[:, :, 3] == 0
    assert np.array_equal(inside[:, :, :3][~hidden], source[~hidden])
    inside[:, :, :3][hidden] = source[hidden]
    assert np.array_equal(output[:, :, 3], view[:, :, 3])
    return output


def cases() -> dict:
    """Select up to 32 subjects per group in advance, independently of predictions."""
    cv2.setNumThreads(1)
    rng = np.random.default_rng(7633)
    images = np.load(TEST / "rgba.npy", mmap_mode="c")
    rows = json.loads((TEST / "manifest.json").read_text())["assets"]
    names = np.array([row["kind"] for row in rows])
    arrays = []
    for group in GROUPS:
        group_ids = np.flatnonzero(names == group)
        indices = rng.choice(group_ids, 32, replace=False)
        arrays.append(indices)
    ids = np.concatenate(arrays)
    references = images[ids, 1]
    items = np.stack(
        [restore(rows[index], image) for index, image in zip(ids, references, strict=True)]
    )
    changed = (items != references).any(-1)
    assert not (changed & (references[..., 3] > 0)).any()
    return dict(
        indices=ids,
        labels=names[ids],
        original=references,
        modified=items,
        changed=changed.mean((1, 2)),
    )


def masked(delta: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Spatial averages of [B,1,H,W] absolute errors, excluding empty regions."""
    return (delta.abs() * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3))


@torch.inference_mode()
def measure(name: str, source: dict) -> dict:
    model, digest = vae_for(name)
    rgba = (
        torch.from_numpy(np.concatenate([source["original"], source["modified"]]))
        .cuda()
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    decoded = (
        torch.cat([model.decode(model.encode(samples)) for samples in rgba.split(8)])
        .float()
        .clamp(0, 1)
    )
    clean, changed = decoded.chunk(2)
    truth = rgba[: len(clean), 3:]
    edge = zones(truth)["edge"]
    delta = changed[:, 3:] - clean[:, 3:]
    associated = changed[:, :3] * changed[:, 3:] - clean[:, :3] * clean[:, 3:]
    diff = (associated.abs() + (associated - delta).abs()) / 2
    measured = dict(
        input_area=source["changed"],
        mae_clean=(clean[:, 3:] - truth).abs().mean((1, 2, 3)).cpu().numpy(),
        mae_source=(changed[:, 3:] - truth).abs().mean((1, 2, 3)).cpu().numpy(),
        edge_clean=masked(clean[:, 3:] - truth, edge).cpu().numpy(),
        edge_source=masked(changed[:, 3:] - truth, edge).cpu().numpy(),
        change=delta.abs().mean((1, 2, 3)).cpu().numpy(),
        composite_change=diff.mean((1, 2, 3)).cpu().numpy(),
    )
    report = dict(weights=digest, groups={}, indices=source["indices"].tolist())
    groups = {key: source["labels"] == key for key in GROUPS}
    groups.update(
        native=np.isin(source["labels"], GROUPS[:4]), photo=np.isin(source["labels"], GROUPS[4:])
    )
    for key, mask in groups.items():
        values = {k: float(np.nanmean(v[mask])) for k, v in measured.items()}
        error = measured["mae_source"][mask] - measured["mae_clean"][mask]
        values["increase_se"] = float(np.std(error, ddof=1) / np.sqrt(len(error)))
        report["groups"][key] = values
        if key in ("native", "photo", "aim_transparent"):
            print(name, key, {k: round(v, 5) for k, v in values.items()}, flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    source = cases()
    for key in GROUPS:
        mask = source["labels"] == key
        print(key, "changed area", round(float(source["changed"][mask].mean()), 5), flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in args.names:
        report = measure(name, source)
        (OUT / (name + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
