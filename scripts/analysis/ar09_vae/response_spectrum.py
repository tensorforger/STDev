"""Separate attenuation from uncorrelated detail using matched Imagenette outputs."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import VALIDATION, pixels
from response_generation import (
    BASE,
    MODES,
    NAMES,
    ROOT,
    destination,
    payload,
    read,
    write_json,
)
from response_swap import paired_parts


def rgb(name: str, mode: str) -> torch.Tensor:
    """Load rendered or ground-truth [3925,128,128,3] RGB bytes in matched class order."""
    if name == "real":
        assert mode == "validation"
        order = torch.randperm(3925, generator=torch.Generator().manual_seed(710))
        return torch.from_numpy(pixels(VALIDATION)[0, order.numpy()])
    folder = destination(name, mode)
    values = torch.from_numpy(np.load(folder / "samples.npy", mmap_mode="c"))
    assert payload(values) == read(folder / "metrics.json")["rgb"]
    return values


def spectrum(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Compute frequency transfer and spatial errors for matched [N,128,128,3] byte RGB pairs."""
    n = 128
    axis = torch.fft.fftfreq(n)
    radius = (axis[:, None].square() + axis[None, :].square()).sqrt()
    masks = (
        torch.stack([(radius >= max(1 / 64, i / 8)) & (radius < (i + 1) / 8) for i in range(4)])
        .flatten(1)
        .double()
    )
    window = torch.hann_window(n, periodic=False)
    window = window[None, :] * window[:, None]
    margin = torch.arange(n)
    margin = torch.minimum(margin, n - 1 - margin)
    distance = torch.minimum(margin[None, :], margin[:, None])
    bins = torch.tensor([0, 8, 16, 32, 64])
    zones = (
        torch.stack(
            [
                (distance >= low) & (distance < high)
                for low, high in zip(bins[:-1], bins[1:], strict=True)
            ]
        )
        .flatten(1)
        .double()
    )
    rows = []
    profiles = []
    for ref, student in zip(a.split(32), b.split(32), strict=True):
        combined = torch.cat([ref, student])
        luminance = combined.float() @ torch.tensor([0.2126, 0.7152, 0.0722])
        x, y = torch.fft.fft2(luminance * window).chunk(2)
        components = torch.stack([x.abs().square(), y.abs().square(), (x.conj() * y).real], 1)
        rows.append(components.flatten(2).double() @ masks.T)
        _, _, r, s = paired_parts(ref, student)
        diff = (ref.float() - student.float()).permute(0, 3, 1, 2)
        maps = torch.stack([z.square().mean(1) for z in (diff, r - s, r, s)], 1)
        profiles.append(maps.flatten(2).double() @ zones.T / zones.sum(1))
    first, second, cross = torch.cat(rows).sum(0)
    projection = cross / first
    extra = second / first - projection.square()
    attenuation = (1 - projection).square()
    error = (first + second - 2 * cross) / first
    torch.testing.assert_close(error, extra + attenuation)
    full, high, ref_energy, student_energy = torch.cat(profiles).mean(0)
    return dict(
        power=(second / first).tolist(),
        projection=projection.tolist(),
        correlation=(cross / (first * second).sqrt()).tolist(),
        unexplained=extra.tolist(),
        attenuation=attenuation.tolist(),
        proportion_unexplained=(extra / error).tolist(),
        zone_lower=bins[:-1].tolist(),
        spatial_rms=full.sqrt().tolist(),
        detail_rms=high.sqrt().tolist(),
        detail_relative=(high / ref_energy).sqrt().tolist(),
        detail_power=(student_energy / ref_energy).tolist(),
    )


def features(name: str, mode: str) -> dict:
    """Compare corresponding Inception embeddings and nearest-class labels conditional on one DiT."""
    groups = [
        torch.load(destination(n, mode) / "features.pt", map_location="cpu", weights_only=True)
        for n in (BASE, name)
    ]
    assert torch.equal(groups[0]["labels"], groups[1]["labels"])
    cosine = functional.cosine_similarity(*(g["features"] for g in groups))
    return dict(
        cosine=float(cosine.mean()),
        class_changes=float((groups[0]["predictions"] != groups[1]["predictions"]).float().mean()),
    )


def main(mode: str, names: list[str]) -> None:
    ref = rgb(BASE, mode)
    rows = {}
    for name in names:
        student = rgb(name, mode)
        row = spectrum(ref, student)
        row.update(features(name, mode))
        item = read(destination(name, mode) / "metrics.json")
        baseline = read(destination(BASE, mode) / "metrics.json")
        assert item["codes"] == baseline["codes"] and item["dit"] == baseline["dit"]
        ratio = np.sum(item["power"], 0) / np.sum(baseline["power"], 0)
        np.testing.assert_allclose(row["power"], ratio, rtol=3e-6)
        rows[name] = row
        print(
            name,
            mode,
            *(
                round(row[k][-1], 4)
                for k in ("power", "projection", "correlation", "proportion_unexplained")
            ),
            round(row["cosine"], 4),
            round(row["class_changes"], 4),
            [round(x, 3) for x in row["detail_relative"]],
            flush=True,
        )
    if mode == "validation":
        target = rgb("real", mode)
        for name in (BASE, *names):
            rows["photo_" + name] = spectrum(target, rgb(name, mode))
    suffix = "" if names == list(NAMES[1:]) else "_" + "_".join(names)
    write_json(ROOT / mode / ("agreement" + suffix + ".json"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "all"))
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    for mode in MODES if args.mode == "all" else (args.mode,):
        main(mode, args.names or list(NAMES[1:]))
