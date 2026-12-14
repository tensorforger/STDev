"""Compare texture on real roundtrips, fixed DiT codes and separately retrained DiT generations."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import (
    RESULTS,
    VALIDATION,
    cache_file,
    get_vae,
    labels,
    pixels,
    write_json,
)
from common import decode as decode_codes
from dit import DiT
from edges import measure
from late_evaluation import FOLDER, checkpoint
from late_steps import TAGS, read
from noise import decode, encode
from prepare import weights_digest
from train import balanced_indices, generate

ROOT = FOLDER / "detail"
BANDS = ("1/64–1/8", "1/8–1/4", "1/4–3/8", "3/8–1/2")


def energy(rgb: torch.Tensor) -> torch.Tensor:
    """From [N,128,128,3] RGB bytes compute [N,4] luma energy in radial frequency bands."""
    assert rgb.dtype == torch.uint8 and rgb.shape[1:] == (128, 128, 3)
    axis = torch.fft.fftfreq(128)
    radius = (axis[:, None].square() + axis[None, :].square()).sqrt()
    masks = torch.stack(
        [(radius >= max(1 / 64, i / 8)) & (radius < (i + 1) / 8) for i in range(4)]
    ).double()
    window = torch.hann_window(128, periodic=False)
    output = []
    for images in rgb.split(64):
        luma = images.float() @ torch.tensor([0.2126, 0.7152, 0.0722])
        spectrum = torch.fft.fft2(luma * window[None, None, :] * window[None, :, None])
        output.append(spectrum.abs().square().double().flatten(1) @ masks.flatten(1).T)
    return torch.cat(output)


def channel_detail(estimated: torch.Tensor, original: torch.Tensor) -> dict:
    """Compare corresponding [N,4] energies by frequencies, with an image-level bootstrap for the pooled top band."""
    rng = np.random.default_rng(20261212)
    summary = estimated.sum(0) / original.sum(0)
    pairs = torch.stack([original[:, -1], estimated[:, -1]], dim=1).numpy()
    boot = []
    for _ in range(40):
        selected = rng.integers(0, len(pairs), (250, len(pairs)))
        sums = pairs[selected].mean(1)
        boot.append(sums[:, 1] / sums[:, 0])
    return dict(
        bands=summary.tolist(), interval=np.quantile(np.concatenate(boot), [0.025, 0.975]).tolist()
    )


@torch.inference_mode()
def frozen(tag: str) -> None:
    start = time.monotonic()
    target = labels(VALIDATION)
    rows = balanced_indices(target, 64, 77361)
    original = torch.from_numpy(np.array(pixels(VALIDATION)[0, rows], copy=True))
    assert original.shape == (640, 128, 128, 3)
    model, digest = checkpoint(tag)
    model.eval().to(memory_format=torch.channels_last)
    restored = []
    for images in original.permute(0, 3, 1, 2).split(8):
        result = decode(model, encode(model, images.float() / 255))
        restored.append(result.movedim(1, -1).mul(255).round().byte())
    rgb = torch.cat(restored)
    generated = read(tag)
    err = ((original.float() - rgb) / 255).square().mean((1, 2, 3))
    record = dict(
        tag=tag,
        digest=digest,
        rows=rows.tolist(),
        psnr=float((-10 * err.log10()).mean()),
        original=energy(original).tolist(),
        restored=energy(rgb).tolist(),
        generated=energy(generated).tolist(),
    )
    write_json(ROOT / f"{tag}.json", record)
    print(tag, "dB", record["psnr"], "seconds", round(time.monotonic() - start), flush=True)


def report(tags: list[str]) -> None:
    records = {}
    data = {}
    for i, tag in enumerate(tags):
        row = json.loads((ROOT / f"{tag}.json").read_text())
        record = {
            k: torch.tensor(row[k], dtype=torch.double)
            for k in ("original", "restored", "generated")
        }
        if i == 0:
            control = row
        else:
            assert control["original"] == row["original"] and control["rows"] == row["rows"]
        data[tag] = record
        measures = dict(
            psnr=row["psnr"],
            roundtrip=channel_detail(record["restored"], record["original"]),
            fixed=channel_detail(record["generated"], data[tags[0]]["generated"]),
        )
        records[tag] = measures
        print(
            tag,
            round(row["psnr"], 4),
            *(
                f"{key} " + str(np.round(measures[key]["bands"], 4).tolist())
                for key in ("roundtrip", "fixed")
            ),
        )
    for i in (1, 3, 5) if tuple(tags) == TAGS else ():
        standard, peaks = tags[i : i + 2]
        for field in ("restored", "generated"):
            paired = channel_detail(data[peaks][field], data[standard][field])
            records[peaks][field + "_relative"] = paired
            print(peaks, field, *np.round([paired["bands"][-1], *paired["interval"]], 4))
    write_json(ROOT / "comparison.json", dict(reference=tags[0], cases=records))


@torch.no_grad()
def sample(name: str) -> tuple[torch.Tensor, torch.Tensor, dict, str]:
    """Get [3925,32,16,16] raw generated means on CUDA, CPU class IDs [3925], reference scores and EMA identity."""
    folder = RESULTS / "quick" / name
    if not (folder / "metrics.json").exists():
        folder = RESULTS / name
    metrics = json.loads((folder / "metrics.json").read_text())
    point = metrics["points"][0] if "points" in metrics else metrics
    assert point["sampling_seed"] == 810 and point["shift"] == 1 and metrics["ema"] == 0.999
    codes = torch.load(cache_file(name), weights_only=True, map_location="cuda")
    assert weights_digest(name) == codes["weights_sha256"] == metrics["weights_sha256"]
    model = DiT().eval()
    model.load_state_dict(torch.load(folder / "05min.pt", map_location="cpu", weights_only=True))
    model.cuda()
    classes = labels(VALIDATION)
    order = torch.randperm(len(classes), generator=torch.Generator().manual_seed(710))
    latents = generate(model, classes[order].cuda(), 810) * codes["deviation"] + codes["center"]
    with (folder / "05min.pt").open("rb") as stream:
        weights = hashlib.file_digest(stream, "sha256").hexdigest()
    return latents, classes[order], point, weights


@torch.no_grad()
def replay(name: str) -> None:
    """Repeat the GPU Euler sampler with each saved DiT and compare to the original 3,925-sample generation metrics."""
    latents, ordered, point, weights = sample(name)
    vae = get_vae(name).eval().requires_grad_(False)
    generated = torch.cat(
        [
            decode_codes(vae, batch).mul(255).round().byte().permute(0, 2, 3, 1).cpu()
            for batch in latents.split(64)
        ]
    ).contiguous()
    assert generated.shape == (3925, 128, 128, 3)
    jump = measure(generated.numpy())
    from metrics import boundary

    profile = boundary(generated)
    assert abs(profile["boundary_vs_midpoint"] - point["boundary_vs_midpoint"]) < 1e-4
    if point.get("coherent_jumps") is not None:
        assert abs(jump["excess"] - point["coherent_jumps"]["excess"]) < 0.00005
    values = energy(generated)
    result = dict(
        name=name,
        weights=weights,
        labels=ordered.tolist(),
        energy=values.tolist(),
        steps=jump,
        ratio=profile["boundary_vs_midpoint"],
        fid=point["fid"],
    )
    write_json(ROOT / "fresh" / f"{name}.json", result)
    print(name, point["fid"], profile["boundary_vs_midpoint"], jump["excess"], flush=True)


def fresh(names: list[str]) -> None:
    order = torch.randperm(3925, generator=torch.Generator().manual_seed(710))
    actual = energy(torch.from_numpy(np.array(pixels(VALIDATION)[0, order], copy=True)))
    summaries = {}
    for i, name in enumerate(names):
        record = json.loads((ROOT / "fresh" / f"{name}.json").read_text())
        assert record["labels"] == labels(VALIDATION)[order].tolist()
        powers = torch.tensor(record["energy"], dtype=torch.double)
        if i == 0:
            reference = powers
        row = dict(
            real=channel_detail(powers, actual),
            relative=channel_detail(powers, reference),
            fid=record["fid"],
            jump=record["steps"]["excess"],
        )
        print(
            name,
            round(row["fid"], 3),
            round(100 * row["jump"], 3),
            "power / real",
            np.round(row["real"]["bands"], 4),
            "vs first",
            np.round(row["relative"]["interval"], 4),
        )
        summaries[name] = row
    write_json(ROOT / "fresh" / "comparison.json", dict(reference=names[0], models=summaries))


def early_decoders(seed: int) -> None:
    """Compare the original decoder-only pilot on the same 640 codes within each model."""
    from decoder_transfer import folder

    rows = {}
    for name in ("0130", "0131"):
        rows[name] = {}
        for mode in ("clean", "half", "excess"):
            rgb = torch.from_numpy(np.load(folder(seed) / f"{name}-{mode}.npy"))
            assert rgb.shape == (640, 128, 128, 3)
            values = energy(rgb)
            if mode == "clean":
                baseline = values
            data = channel_detail(values, baseline)
            rows[name][mode] = data
            print(name, mode, np.round(data["bands"], 5), np.round(data["interval"], 5))
    write_json(ROOT / f"decoder-only-{seed}.json", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--decoder-seed", type=int)
    args = parser.parse_args()
    if args.decoder_seed is not None:
        assert not torch.cuda.is_available()
        early_decoders(args.decoder_seed)
        return
    if args.report_only:
        if args.fresh:
            fresh(args.names)
        else:
            report(args.names or list(TAGS))
        return
    assert args.names
    for name in args.names:
        if args.fresh:
            replay(name)
        else:
            assert not torch.cuda.is_available()
            frozen(name)


if __name__ == "__main__":
    main()
