"""Evaluate short CPU continuations of 0131 on a separate, fixed native-resolution Axis subset."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.fid import split_into_patches

sys.path.insert(0, str(Path(__file__).parent))
import frequency
from decoder_inputs import DESTINATION, weights_digest
from late_phase import BASE, FOLDER, verify_parent, write_json
from noise import decode, encode, model_for
from patch_effect import CACHE, DIMENSION, TILES, digest, distance, moments, network, save
from patch_effect import DESTINATION as FULL
from training_curve import OUTPUT as CURVES

IMAGES = 128
OUTPUT = FOLDER / f"axis{IMAGES}"


def checkpoint(tag: str) -> tuple[torch.nn.Module | None, str]:
    """Load unmodified pilot weights into the same local graph for all CPU evaluations."""
    if tag == "original":
        return None, "original"
    if tag in (BASE, "0130"):
        return model_for(tag, "cpu"), weights_digest(tag)
    model = model_for(BASE, "cpu")
    source = json.loads((FOLDER / f"{tag}.json").read_text())
    path = DESTINATION / f"joint_{tag}.pt"
    signature = digest(path)
    verify_parent(source)
    assert signature == source["checkpoint"]
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model, signature


def paired_kernel(reference: torch.Tensor, generated: torch.Tensor) -> torch.Tensor:
    """From [N,16,2048] patch features get a symmetric [N,N] MMD kernel on pairs of photos."""
    n = len(reference)
    assert reference.shape == generated.shape == (n, TILES, DIMENSION)
    x, y = [t.flatten(0, 1).double() for t in (reference, generated)]

    def kernel(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Cubic kernel between [16N,2048] rows, averaged over [N,16,N,16] patch pairs."""
        gram = (u @ v.T / DIMENSION + 1).pow(3)
        return gram.view(n, TILES, n, TILES).mean((1, 3))

    xy = kernel(x, y)
    return kernel(x, x) + kernel(y, y) - xy - xy.T


def estimates(kernel: torch.Tensor) -> torch.Tensor:
    """Unbiased [N,N] photo-pair MMD and its N leave-one-photo-out values in a vector [N+1]."""
    n = len(kernel)
    matrix = kernel.clone()
    matrix.fill_diagonal_(0)
    total = matrix.sum()
    return torch.cat(
        ((total / (n * (n - 1))).view(1), (total - 2 * matrix.sum(0)) / ((n - 1) * (n - 2)))
    )


def check() -> None:
    generator = torch.Generator().manual_seed(765)
    x = torch.randn(5, TILES, DIMENSION, generator=generator)
    y = torch.randn(x.shape, generator=generator)
    torch.testing.assert_close(
        paired_kernel(x, x), torch.zeros((5, 5), dtype=torch.float64), atol=1e-10, rtol=0
    )
    matrix = paired_kernel(x, y)
    values = estimates(matrix)
    for i in range(len(x)):
        selected = torch.arange(len(x)) != i
        parts = paired_kernel(x[selected], y[selected])
        torch.testing.assert_close(
            values[i + 1], parts[~torch.eye(len(parts), dtype=torch.bool)].mean()
        )
    torch.testing.assert_close(values[1:].mean(), values[0])
    torch.testing.assert_close(matrix, paired_kernel(y, x))


@torch.inference_mode()
def extract(tag: str, smoke: bool) -> None:
    """Record CPU float32 posterior mean roundtrips as 16 frozen Inception vectors per photo."""
    start = time.monotonic()
    rgb = np.load(CACHE / "rgb.npy", mmap_mode="c")
    assert rgb.dtype == np.uint8 and rgb.shape == (1000, 1024, 1024, 3)
    curve = json.loads((CURVES / f"axis{IMAGES}" / BASE / "curve.json").read_text())
    indices = ((np.arange(IMAGES) + 0.5) * len(rgb) / IMAGES).astype(int)
    assert [f"{i:04d}" for i in indices] == curve["samples"]
    if smoke:
        indices = indices[:2]
    source = hashlib.sha256()
    model, signature = checkpoint(tag)
    inception = network("cpu").to(memory_format=torch.channels_last)
    chunks = []
    psnr = []
    spectra = []
    for i in indices:
        source.update(rgb[i])
        pixels = torch.from_numpy(rgb[i : i + 1]).permute(0, 3, 1, 2)
        if model is not None:
            images = pixels.float() / 255
            result = decode(model, encode(model, images))
            pixels = result.mul(255).round().byte()
            error = (images.double() - (pixels.float() / 255).double()).square().mean()
            psnr.append(float(-10 * error.log10()))
            spectra.append(frequency.statistics(pixels.float() / 255, images))
        patches = split_into_patches(pixels, 256).contiguous(memory_format=torch.channels_last)
        chunks.append(inception(patches).cpu())
    values = torch.stack(chunks)
    assert values.shape == (len(indices), TILES, DIMENSION) and torch.isfinite(values).all()
    result = dict(
        tag=tag, sha256=signature, photos=source.hexdigest(), indices=indices.tolist(), psnr=psnr
    )
    if model is None:
        previous = torch.from_numpy(np.load(FULL / "original.npy", mmap_mode="r")[indices])
        drift = values - previous
        result.update(
            cuda_feature_rms=float(drift.square().mean().sqrt()),
            cuda_feature_max=float(drift.abs().max()),
        )
        print(
            "CPU versus GPU features",
            result["cuda_feature_rms"],
            result["cuda_feature_max"],
            float(previous.square().mean().sqrt()),
            flush=True,
        )
        relative = drift.flatten(1).norm(dim=1) / previous.flatten(1).norm(dim=1)
        result["maximum_relative"] = float(relative.max())
        assert result["maximum_relative"] < 0.01
        distances = torch.cdist(values.flatten(0, 1), previous.flatten(0, 1))
        nearest = distances.argmin(1)
        target_features = previous.flatten(0, 1)
        assert torch.equal(target_features[nearest], target_features)
        result["identical_feature_ties"] = int((nearest != torch.arange(len(nearest))).sum())
    print(
        tag,
        "photos",
        len(indices),
        "seconds",
        round(time.monotonic() - start, 2),
        "PSNR",
        round(np.mean(psnr), 5) if psnr else result["cuda_feature_rms"],
        flush=True,
    )
    if not smoke:
        path = OUTPUT / f"{tag}.npy"
        if model is not None:
            spectrum = OUTPUT / f"{tag}_frequency.npy"
            frequency.save(spectrum, spectra)
            result["spectra"] = digest(spectrum)
        if path.exists():
            previous = torch.from_numpy(np.load(path))
            torch.testing.assert_close(values, previous, rtol=0.0001, atol=0.0001)
        save(path, values)
        write_json(OUTPUT / f"{tag}.json", dict(**result, features=digest(path)))


def report(tags: list[str]) -> None:
    """Compare FID, paired unbiased KID and PSNR for identical photographs with frozen pilot weights."""

    def load(tag: str) -> tuple[torch.Tensor, dict]:
        """Get CPU [128,16,2048] float32 features and photo identity from disk."""
        meta = json.loads((OUTPUT / f"{tag}.json").read_text())
        path = OUTPUT / f"{tag}.npy"
        assert meta["tag"] == tag and digest(path) == meta["features"]
        values = torch.from_numpy(np.load(path))
        assert values.shape == (IMAGES, TILES, DIMENSION)
        return values, meta

    original, reference = load("original")
    old = moments(original)
    print("model dB delta SE subset_FID KID_x1M delta paired_SE (vs first)")
    rows = []
    for name in tags:
        values, record = load(name)
        assert all(record[k] == reference[k] for k in ("indices", "photos"))
        psnr = np.asarray(record["psnr"])
        assert psnr.shape == (IMAGES,)
        fid = distance(old, moments(values))
        kid = estimates(paired_kernel(original, values)).numpy() * 1e6
        if not rows:
            first = kid
            baseline = psnr
        spectrum = OUTPUT / f"{name}_frequency.npy"
        assert record["spectra"] == digest(spectrum)
        by_image = np.load(spectrum)
        estimates_by_draw = frequency.estimates(by_image)
        if not rows:
            ground = by_image[:, :, 0]
            standard = estimates_by_draw
        np.testing.assert_array_equal(by_image[:, :, 0], ground)
        intervals = np.quantile((estimates_by_draw - standard)[1:], [0.025, 0.975], axis=0)
        effects = psnr - baseline
        differences = kid - first
        se = differences[1:].std() * np.sqrt(IMAGES - 1)
        result = dict(
            psnr=float(psnr.mean()),
            psnr_delta=float(effects.mean()),
            psnr_se=float(effects.std(ddof=1) / np.sqrt(IMAGES)),
            subset_patch_fid=fid,
            kid_micro=float(kid[0]),
            kid_delta=float(differences[0]),
            kid_se=float(se),
        )
        print(name, *(round(x, 6) for x in result.values()), flush=True)
        rows.append(
            dict(
                name=name,
                **result,
                bands=frequency.NAMES,
                metrics=["power", "gain", "projection", "remaining", "correlation", "error"],
                ratios=estimates_by_draw[0].tolist(),
                delta_ci=intervals.tolist(),
            )
        )
    write_json(
        OUTPUT / ("comparison-" + "-".join(tags) + ".json"), dict(reference=tags[0], rows=rows)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    if args.report_only:
        report(args.names)
    else:
        if args.smoke:
            check()
        for name in args.names:
            extract(name, args.smoke)


if __name__ == "__main__":
    main()
