"""Evaluate alternate 0130 decoders on the same saved Steppe outputs and posterior means."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from stdev.benchmark.fid import split_into_patches
from stdev.benchmark.image_quality import FID_PATCH_SIZE, QUALITY_BATCH_SIZE
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(Path(__file__).parent))
import frequency
from color_steps import CONDITIONS, measure
from decoder_inputs import DESTINATION, model_for, weights_digest
from decoder_pilot import OUTPUT as PILOT
from decoder_pilot import TRANSFER
from late_evaluation import estimates, paired_kernel
from linear_upscale import indices
from noise import decode
from patch_effect import CACHE, DIMENSION, TILES, digest, distance, moments, network, save
from patch_effect import DESTINATION as FULL
from protocol import Experiment, scales, write_json
from steppe import read
from steppe_steps import estimate
from texture import header

NAME = "0130"
MODES = ("parent", *TRANSFER)
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "steppe_decoder" / NAME
EXAMPLES = {350: (289, 140), 841: (374, 32)}
IMAGES = DEV_DIRECTORY / "ar09_vae" / "images" / "steppe"
TASKS = ("steppe", "roundtrip")


def decoder(mode: str, device: str = "cuda") -> tuple[torch.nn.Module, str]:
    """Require the same 0130 encoder and identical inputs in every continuation."""
    model = model_for(NAME, "cpu")
    signature = weights_digest(NAME)
    if mode != "parent":
        base = read(PILOT / NAME / "clean_1.json")
        current = read(PILOT / NAME / f"{mode}_1.json")
        assert signature == current["weights"] and current["mode"] == mode
        for key in ("weights", "denoiser", "photos", "model", "sigma", "seed", "draws"):
            assert current[key] == base[key]
        path = DESTINATION / f"stage_{NAME}_{mode}_1.pt"
        signature = digest(path)
        assert current["checkpoint"] == signature
        state = torch.load(path, map_location="cpu", weights_only=True)
        changed = [
            key for key, value in model.state_dict().items() if not torch.equal(value, state[key])
        ]
        assert changed and all(key.startswith("decoder.") for key in changed)
        model.load_state_dict(state)
    return model.requires_grad_(False).eval().to(
        device,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        memory_format=torch.channels_last,
    ), signature


def sources(rows: np.ndarray) -> tuple[dict[str, torch.Tensor], str, dict]:
    """Read paired [N,32,128,128] HR and predicted raw BF16-model codes as CPU float32."""
    experiment = Experiment(NAME, False)
    high, _ = experiment.maps(True)
    folder = experiment.output / "benchmark"
    record = read(folder / "metrics.json")
    assert record["settings"]["weights"] == digest(experiment.output / "model.safetensors")
    assert read(experiment.output / "train.json")["statistics"] == experiment.statistics()
    details = read(folder / "per_image.json")
    assert details["step_masks"] == list(CONDITIONS)
    assert details["sample_names"] == [f"{i:04d}" for i in range(1000)]
    saved = torch.load(folder / "predictions.pt", weights_only=True, map_location="cpu", mmap=True)
    predicted = saved["predicted"][[saved["indices"].index(i) for i in rows]]
    raw = torch.from_numpy(high[rows])
    assert predicted.shape == raw.shape == (len(rows), 32, 128, 128)
    _, spread, _ = scales(experiment.statistics(), "cpu")
    error = ((predicted - raw) / spread).square().mean((1, 2, 3))
    np.testing.assert_allclose(
        np.array(details["standardized_latent_mse_hr"])[rows], error, rtol=3e-6
    )
    signature = hashlib.sha256(predicted.numpy())
    signature.update(raw.numpy())
    return dict(steppe=predicted, roundtrip=raw), signature.hexdigest(), details


def control(
    task: str, rows: np.ndarray, details: dict, result: dict, features: torch.Tensor
) -> None:
    """Check original decoder agreement against archived scalar metrics and [N,16,2048] patch features."""
    if task == "steppe":
        path = Experiment(NAME, False).output / "benchmark" / "patch_features.npy"
        np.testing.assert_allclose(
            np.asarray(details["psnr"])[rows], result["psnr"], atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(
            np.asarray(details["color_steps"])[rows], result["counts"], rtol=1e-6
        )
    else:
        path = FULL / f"{NAME}.npy"
    reference = torch.from_numpy(np.load(path, mmap_mode="r")[rows])
    delta = features - reference
    result.update(
        feature_rms=float(delta.square().mean().sqrt()), feature_max=float(delta.abs().max())
    )
    print("Replay", task, result["feature_rms"], result["feature_max"], flush=True)
    torch.testing.assert_close(features, reference, rtol=0, atol=0)


def crop_examples(model: torch.nn.Module, mode: str) -> None:
    """Write two predetermined RGB crops of 0130 decoded with each set of weights."""
    rows = np.array([*EXAMPLES, 0, 1])
    inputs, _, _ = sources(rows)
    truth = torch.from_numpy(np.load(CACHE / "rgb.npy", mmap_mode="c")[rows])
    predicted = decode(model, inputs["steppe"].cuda()).mul(255).round().byte().movedim(1, -1).cpu()
    for i, (row, (x, y)) in enumerate(EXAMPLES.items()):
        for name, pixels in ((mode, predicted), ("original", truth)):
            if name == "original" and mode != "parent":
                continue
            cropped = pixels[i, y : y + 216, x : x + 216]
            assert cropped.shape == (216, 216, 3)
            Image.fromarray(cropped.numpy()).save(OUTPUT / f"{name}_{row}.png")


def summarize(counts: torch.Tensor, spectra: torch.Tensor) -> dict:
    """Aggregate [N,3,2,4] step counts and [N,16,3] luma spectra, keeping the masks separate."""
    ratios = frequency.ratios(spectra.sum(0).numpy())
    return dict(
        steps={name: estimate(counts[:, i])[0] for i, name in enumerate(CONDITIONS)},
        power=float(ratios[3, 0]),
        correlation=float(ratios[3, 4]),
        gain=float(ratios[3, 1]),
    )


@torch.inference_mode()
def extract(mode: str, smoke: bool) -> None:
    start = time.monotonic()
    rows = indices(1000)
    if smoke:
        rows = rows[:QUALITY_BATCH_SIZE]
    model, weights = decoder(mode)
    inputs, signature, details = sources(rows)
    truth = torch.from_numpy(np.load(CACHE / "rgb.npy", mmap_mode="c")[rows]).movedim(-1, 1)
    original = torch.from_numpy(np.load(FULL / "original.npy", mmap_mode="r")[rows])
    inception = network("cuda")
    if not smoke:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        crop_examples(model, mode)
    record = dict(
        mode=mode,
        weights=weights,
        inputs=signature,
        indices=rows.tolist(),
        photos=hashlib.sha256(truth.numpy().tobytes()).hexdigest(),
    )
    for task in TASKS:
        errors, all_counts, values, chunks = [], [], [], []
        batch = QUALITY_BATCH_SIZE if task == "steppe" else 4
        for first in range(0, len(rows), batch):
            part = slice(first, first + batch)
            target = truth[part].cuda().float() / 255
            output = torch.cat([decode(model, code.cuda()) for code in inputs[task][part].split(4)])
            pixels = output.mul(255).round().byte()
            quantized = pixels.float() / 255
            errors.append((quantized.double() - target.double()).square().mean((1, 2, 3)).cpu())
            all_counts.append(measure(quantized, target).cpu())
            values.append(frequency.statistics(quantized, target))
            patches = split_into_patches(pixels, FID_PATCH_SIZE)
            chunks.append(inception(patches).reshape(len(pixels), TILES, DIMENSION).cpu())
        features = torch.cat(chunks)
        counts, spectra = torch.cat(all_counts), torch.cat(values)
        assert features.shape == original.shape and features.isfinite().all()
        psnr = -10 * torch.cat(errors).log10()
        result = dict(
            psnr=psnr.tolist(),
            counts=counts.tolist(),
            spectra=spectra.tolist(),
            **summarize(counts, spectra),
        )
        if mode == "parent":
            control(task, rows, details, result, features)
        if not smoke:
            save(OUTPUT / f"{mode}_{task}.npy", features)
            result["patch_fid"] = distance(moments(original), moments(features))
            result["kid"] = (estimates(paired_kernel(original, features)) * 1e6).tolist()
        record[task] = result
        print(
            mode,
            task,
            result.get("patch_fid"),
            float(psnr.mean()),
            result["steps"]["prediction"]["excess"],
            result["power"],
            result["correlation"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    if not smoke:
        write_json(OUTPUT / f"{mode}.json", record)


def sheet() -> None:
    labels = (
        "Axis original",
        "0130 parent",
        "Matched updates",
        "Relative penalty",
        "Stronger texture",
        "Both changes",
    )
    width, gap, left = 216, 8, 24
    image = Image.new("RGB", (left * 2 + len(labels) * (width + gap) - gap, 682), "#10232e")
    draw = ImageDraw.Draw(image)
    header(draw, left, 34, "One Steppe prediction, five decoders", 26, True)
    header(
        draw,
        left,
        68,
        "Fixed 0130 encoder and 2× upscaler    /    120 min each    /    All updates use the same 2,048 training crops",
        19,
    )
    for x, (mode, label) in enumerate(zip(("original", *MODES), labels, strict=True)):
        start = left + x * (width + gap)
        header(draw, start, 111, label, 19, True)
        for t, row in enumerate(EXAMPLES):
            y = 135 + t * (width + 34)
            with Image.open(OUTPUT / f"{mode}_{row}.png") as crop:
                assert crop.size == (width, width)
                image.paste(crop, (start, y))
            if x == 0:
                header(draw, start, y + width + 16, f"Axis {row:04d}   /   216 px crop", 15)
    header(
        draw,
        left,
        654,
        "Matched updates use Gram weight 0.6. Stronger texture uses 2.4. The relative penalty limits uneven changes across pixel positions.",
        17,
    )
    IMAGES.mkdir(parents=True, exist_ok=True)
    image.save(IMAGES / "fixed-predictions-0130.png")


def references(records: dict) -> dict:
    """Compare fixed decoder changes with the original Steppe models on the same Axis subset."""
    from patch_effect import steps_root

    rows = indices(1000)
    assert rows.tolist() == records["parent"]["indices"]
    source = torch.from_numpy(np.load(FULL / "original.npy", mmap_mode="c")[rows])
    observations = {}
    for name in ("flux2", "0132", "0133"):
        path = steps_root(name, 120)
        original = read(path / "per_image.json")
        assert original["sample_names"] == [f"{i:04d}" for i in range(1000)]
        features = torch.from_numpy(np.load(path / "patch_features.npy", mmap_mode="c")[rows])
        spectra = torch.from_numpy(np.load(path / "frequency.npy", mmap_mode="c")[rows])
        counts = torch.tensor(original["color_steps"], dtype=torch.double)[rows]
        stats = read(path / "metrics.json")["settings"]
        assert stats["minute"] == 120 and stats["steps"] == 30 and not stats["hff"]
        np.testing.assert_allclose(
            spectra[:, :, 0].numpy(),
            np.array(records["parent"]["steppe"]["spectra"])[:, :, 0],
            rtol=2e-6,
        )
        observations[name] = dict(
            weights=stats["weights"],
            counts=counts.tolist(),
            psnr=np.asarray(original["psnr"])[rows].tolist(),
            patch_fid=distance(moments(source), moments(features)),
            kid=(estimates(paired_kernel(source, features)) * 1e6).tolist(),
            **summarize(counts, spectra),
        )
    for mode in MODES:
        observations[mode] = records[mode]["steppe"]
    summaries = {}
    for mode, item in observations.items():
        kid = np.array(item["kid"]) - np.array(observations["baseline"]["kid"])
        step = item["steps"]["prediction"]
        observed = estimate(torch.as_tensor(item["counts"], dtype=torch.double)[:, 1])[1]
        control = estimate(
            torch.as_tensor(observations["baseline"]["counts"], dtype=torch.double)[:, 1]
        )[1]
        n = len(rows)
        summaries[mode] = dict(
            patch=item["patch_fid"],
            psnr=float(np.mean(item["psnr"])),
            boundary=step["boundary"],
            midpoint=step["midpoint"],
            excess=step["excess"],
            excess_se=float((observed - control).std(ddof=1) / np.sqrt(n)),
            power=item["power"],
            correlation=item["correlation"],
            kid=item["kid"][0],
            delta_kid=float(kid[0]),
            se_kid=float(kid[1:].std() * np.sqrt(n - 1)),
        )
        print(mode, *np.round(list(summaries[mode].values()), 5))
    write_json(OUTPUT / "summary.json", dict(indices=rows.tolist(), summaries=summaries))
    return summaries


def comparison(data: dict) -> None:
    """Chart the step excess and subset patch FID in their respective units."""
    image = Image.new("RGB", (1510, 869), "#10232e")
    draw = ImageDraw.Draw(image)
    header(draw, 40, 45, "Reducing grid artifacts leaves most of the upscaling gap", 31, True)
    header(
        draw,
        40,
        85,
        "Steppe 2×   /   128 fixed Axis photos at 1024 px   /   Same scratch predictions for all five 0130 decoders",
        20,
    )
    rows = [
        ("flux2", "FLUX.2 full", "#85a5bc"),
        ("0132", "0132   local FLUX.2", "#53d2b6"),
        ("0133", "0133   local KVAE", "#53d2b6"),
        ("parent", "0130   original", "#e6b778"),
        ("baseline", "0130   matched updates", "#e6b778"),
        ("relative", "0130   relative penalty", "#f78d6a"),
        ("texture", "0130   stronger texture", "#e6b778"),
        ("texture_relative", "0130   penalty + texture", "#e6b778"),
    ]
    header(draw, 40, 150, "Decoder", 18, True)
    header(draw, 365, 150, "Excess 8 px steps  /  pp", 18, True)
    header(draw, 941, 150, "Subset patch FID", 18, True)
    for start, limit in ((365, 0.36), (941, 18)):
        for t in (0, 0.5, 1.0):
            x = start + 410 * t
            draw.line((x, 180, x, 670), fill="#2b4856")
            label = f"{limit * t:.2f}" if limit < 1 else str(int(limit * t))
            header(draw, x, 691, label, 16, False, "mm")
    for i, (name, title, fill) in enumerate(rows):
        value = data[name]
        y = 207 + i * 62
        header(draw, 40, y, title, 19, name in ("baseline", "relative"))
        for key, start, limit, digits in (("excess", 365, 0.36, 3), ("patch", 941, 18, 3)):
            item = value[key]
            assert 0 <= item < limit
            x = start + round(410 * item / limit)
            draw.rectangle((start, y - 12, x, y + 12), fill=fill)
            header(draw, x + 12, y, f"{item:.{digits}f}", 17, True)
    draw.line((40, 727, 1470, 727), fill="#416073")
    header(
        draw,
        40,
        764,
        f"Against matched updates, the penalty cuts step excess by {1 - data['relative']['excess'] / data['baseline']['excess']:.0%} while retaining {data['relative']['power'] / data['baseline']['power']:.1%} of fine-detail power.",
        21,
        True,
    )
    header(
        draw,
        40,
        801,
        "The four decoder fits share all 2,048 training crops. Each reference has its own upscaler trained for 120 minutes.",
        18,
    )
    header(
        draw,
        40,
        833,
        "Lower is better for both measures. Subset patch FID uses 2,048 patches and has a different scale from the official 1k score.",
        17,
    )
    image.save(IMAGES / "decoder-response-0130.png")


def report() -> None:
    records = {mode: read(OUTPUT / f"{mode}.json") for mode in MODES}
    for key in ("inputs", "indices", "photos"):
        assert all(record[key] == records["parent"][key] for record in records.values())
    for task in TASKS:
        print(task, "patch FID, PSNR, step excess pp, fixed mask pp, finest power, corr, KID x1M")
        for mode, record in records.items():
            row = record[task]
            print(
                mode,
                *(
                    round(x, 5)
                    for x in (
                        row["patch_fid"],
                        np.mean(row["psnr"]),
                        row["steps"]["prediction"]["excess"],
                        row["steps"]["source_mask"]["excess"],
                        row["power"],
                        row["correlation"],
                        row["kid"][0],
                    )
                ),
            )
        for new, base in (
            ("baseline", "parent"),
            ("relative", "baseline"),
            ("texture", "baseline"),
            ("texture_relative", "texture"),
            ("texture_relative", "relative"),
        ):
            after, before = records[new][task], records[base][task]
            kid = np.asarray(after["kid"]) - np.asarray(before["kid"])
            n = len(kid) - 1
            psnr = np.asarray(after["psnr"]) - np.asarray(before["psnr"])
            steps = [
                estimate(torch.as_tensor(item["counts"], dtype=torch.float64)[:, 1])[1]
                for item in (after, before)
            ]
            change = (
                after["steps"]["prediction"]["excess"] - before["steps"]["prediction"]["excess"]
            )
            print(
                new,
                "minus",
                base,
                "KID, PSNR, excess ±SE",
                *(
                    round(x, 5)
                    for x in (
                        kid[0],
                        kid[1:].std() * np.sqrt(n - 1),
                        psnr.mean(),
                        psnr.std(ddof=1) / np.sqrt(n),
                        change,
                        (steps[0] - steps[1]).std(ddof=1) / np.sqrt(n),
                    )
                ),
            )
    sheet()
    comparison(references(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        assert not args.modes and not args.smoke
        report()
    else:
        assert args.modes and all(mode in MODES for mode in args.modes)
        for mode in args.modes:
            extract(mode, args.smoke)
