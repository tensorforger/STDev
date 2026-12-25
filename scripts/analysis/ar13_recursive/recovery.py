"""Measure how a real upstream error changes with one more enlargement at fixed noise."""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handoff import (
    AXIS,
    COMMIT,
    HOLDOUT,
    OUTPUT,
    RELEASE,
    Handoff,
    TranslateSettings,
    UpscaleSettings,
    filename,
    public,
    write,
)
from local_texture import contrast
from resampling import decode

ROOT = OUTPUT / "recovery"


def components(
    clean: Tensor, input_view: Tensor, target: Tensor, direct: Tensor, output: Tensor
) -> dict:
    """Measure registered input and output differences in byte-scale RGB.

    clean, input_view: [1,3,512,512] decoded Ay observations, float.
    target, direct, output: [1,3,1024,1024] truth and two final decodes, float.
    The direct and observed outputs must use the same weights and Gaussian sample.
    """
    if (
        clean.shape != input_view.shape
        or direct.shape != target.shape
        or output.shape != target.shape
    ):
        raise ValueError("The two paths need the same field of view")
    if clean.shape[-2:] != tuple(i // 2 for i in output.shape[-2:]):
        raise ValueError("The final pass must double the resolution")

    def rms(x: Tensor) -> Tensor:
        """RMS across one batch of BCHW residuals in byte levels."""
        return x.square().mean().sqrt()

    def down(x: Tensor) -> Tensor:
        """Average adjacent 2×2 sample blocks of [1,3,1024,1024] byte-scale RGB."""
        return functional.avg_pool2d(x, 2)

    initial = input_view - clean
    difference = down(output - direct)
    input_rms = rms(initial)
    common = down(target)
    current = down(output)
    fine = output - functional.interpolate(current, scale_factor=2, mode="nearest")
    detail = target - functional.interpolate(common, scale_factor=2, mode="nearest")
    fields = dict(
        initial=input_rms,
        passed=rms(difference),
        gain=rms(difference) / input_rms,
        retained=(initial * difference).mean() / input_rms.square(),
        before=rms(input_view - common),
        after=rms(current - common),
        direct=rms(down(direct) - common),
        detail=rms(fine),
        detail_truth=rms(detail),
        detail_error=rms(fine - detail),
        psnr=-10
        * ((output / 255 - target / 255).double().square().mean().clamp_min(1e-12)).log10(),
    )
    values = torch.stack(tuple(fields.values())).cpu().tolist()
    if not np.isfinite(values).all():
        raise ValueError("The input intervention must be nonzero and the results finite")
    return dict(zip(fields, values, strict=True))


def project(
    chain: Handoff,
    clean: Tensor,
    first: Tensor,
    translated: Tensor | None,
    target: Tensor,
    index: int,
    verify: bool,
    texture: bool = False,
) -> dict:
    """Run two consumers on each CPU BCHW 512² observation, scored against CUDA 1024² RGB.

    clean is public Ay at 512². first is the public 256² source, translated is optional native
    input at 512². target is [1,3,1024,1024] float RGB in byte levels.
    """
    pipe = chain.pipe
    observations = {"clean": clean}
    raw = first
    if pipe.translator is not None:
        raw = pipe.translator.translate(first, TranslateSettings(seed=917))
        observations["translation"] = pipe.translator.translate(
            translated, TranslateSettings(seed=917)
        )
    for prefix, module in chain.models.items():
        observations[prefix] = module.upscale(
            raw, UpscaleSettings(seed=index, hff=-1.0, guidance=1.0)
        )
    before = {name: decode(pipe, code).float() for name, code in observations.items()}
    terminal = UpscaleSettings(seed=index + 100000, hff=-1.0, guidance=1.0)
    rows = {}
    for label, module in chain.models.items():
        codes = {name: module.upscale(state, terminal) for name, state in observations.items()}
        if verify:
            for prefix in ("S", "R"):
                torch.testing.assert_close(
                    codes[prefix], chain.latents(first, index, prefix + label), rtol=0, atol=0
                )
        direct = decode(pipe, codes.pop("clean")).float()
        for name, result in codes.items():
            output = decode(pipe, result).float()
            values = components(before["clean"], before[name], target, direct, output)
            if texture:
                extras = contrast(output, target)
                numbers = torch.cat(list(extras.values())).cpu().tolist()
                values.update(dict(zip(extras, numbers, strict=True)))
            rows.setdefault(name, {})[label] = values
    return rows


@torch.inference_mode()
def test(args: argparse.Namespace, case: str) -> None:
    """Keep the released translator, decoder and both noise draws fixed across all paths."""
    source, size = case.split(":")
    chain = Handoff(source, int(size), "SR", args.release)
    dataset = HOLDOUT if args.holdout else AXIS
    indices = np.linspace(0, 999, 2 if args.smoke else args.count).round().astype(int).tolist()
    path = ROOT / args.label / dataset.name / str(args.count) / (case.replace(":", "_") + ".json")
    identity = dict(
        case=case,
        files=chain.files,
        runtime=COMMIT,
        dataset=dataset.name,
        indices=indices,
        translator_seed=917,
        terminal_offset=100000,
        hff=-1.0,
        guidance=1.0,
    )
    if args.texture:
        identity["texture"] = "local_32"
    if not args.smoke and path.is_file():
        data = json.loads(path.read_text())
        if data["identity"] != identity or len(data["rows"]) != len(indices):
            raise ValueError(path)
        return

    def inputs(name: str, side: int) -> Tensor:
        """Public CPU BCHW native means for indexed 512² or 256² observations."""
        codes = np.load(filename(dataset, name, side), mmap_mode="r")
        if len(codes) != 1000:
            raise ValueError(name)
        return public(name, torch.from_numpy(codes[indices]))

    clean = inputs("ay", 512)
    first = inputs(source, 256)
    native = inputs(source, 512) if source != "ay" else None
    truth = np.load(dataset / "rgb.npy", mmap_mode="r")
    digest = hashlib.sha256()
    for codes in [clean, first] + ([] if native is None else [native]):
        digest.update(codes.contiguous().numpy())
    rows = []
    for i, index in enumerate(indices):
        view = slice(i, i + 1)
        digest.update(truth[index])
        target = torch.tensor(truth[index], device="cuda").permute(2, 0, 1)[None].float()
        rows.append(
            project(
                chain,
                clean[view],
                first[view],
                None if native is None else native[view],
                target,
                index,
                i == 0,
                texture=args.texture,
            )
        )
    if not args.smoke:
        path.parent.mkdir(exist_ok=True, parents=True)
        write(path, dict(identity=identity, inputs=digest.hexdigest(), rows=rows))
    print(case, len(rows), list(rows[0]), flush=True)


def check_scores(data: dict, label: str) -> int:
    """Compare full-image fidelity to separately rendered public 4× baselines, if present."""
    settings = data["identity"]
    source, size = settings["case"].split(":")
    cases = {
        "SS": ("deployment", f"{source}_{size}_4_control"),
        "SR": ("handoff/" + label, f"{source}_{size}_SR"),
        "RS": ("handoff/" + label, f"{source}_{size}_RS"),
        "RR": (label, f"{source}_{size}_4_upscaler"),
    }
    checked = 0
    for order, (folder, name) in cases.items():
        path = OUTPUT / folder / settings["dataset"] / (name + ".json")
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        trained = "replacement" if order == "RR" else "upscaler"
        for key, digest in record["files"].items():
            if settings["files"][trained if key == "upscaler" else key] != digest:
                raise ValueError(path)
        with safe_open(path.with_suffix(".safetensors"), framework="np") as handle:
            expected = handle.get_tensor("psnr")[settings["indices"]]
        observed = [row[order[0]][order[1]]["psnr"] for row in data["rows"]]
        np.testing.assert_allclose(expected, observed, rtol=0, atol=1e-4, err_msg=str(path))
        checked += 1
    return checked


def compare(rows: list[dict], origin: str) -> dict:
    """Pair by image, then select the highest initial RMS decile independently of both consumers."""
    values = {
        name: {
            key: np.array([item[origin][name][key] for item in rows])
            for key in rows[0][origin][name]
        }
        for name in ("S", "R")
    }
    for field in ("initial", "before", "detail_truth"):
        np.testing.assert_array_equal(values["S"][field], values["R"][field])
    ordered = values["S"]["initial"].argsort(kind="stable")
    groups = {}
    for cohort, selected in (("all", ordered), ("high", ordered[-len(rows) // 10 :])):
        means = {
            variant: {field: float(scores[selected].mean()) for field, scores in record.items()}
            for variant, record in values.items()
        }
        deltas = {}
        for key in ("passed", "gain", "retained", "after", "detail", "detail_error", "psnr"):
            difference = (values["R"][key] - values["S"][key])[selected]
            deltas[key] = dict(
                mean=float(difference.mean()),
                se=float(difference.std(ddof=1) / len(selected) ** 0.5),
                lower=int((difference < 0).sum()),
            )
        groups[cohort] = dict(count=len(selected), means=means, deltas=deltas)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True, help="source:size")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    parser.add_argument("--count", type=int, choices=(100, 200, 1000), default=1000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--texture", action="store_true")
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if not args.summary:
        for spec in args.cases:
            test(args, spec)
            gc.collect()
            torch.cuda.empty_cache()
        return
    dataset = HOLDOUT if args.holdout else AXIS
    output = {}
    for case in args.cases:
        path = (
            ROOT / args.label / dataset.name / str(args.count) / (case.replace(":", "_") + ".json")
        )
        data = json.loads(path.read_text())
        if len(data["rows"]) != args.count or data["identity"]["case"] != case:
            raise ValueError(path)
        if args.texture and data["identity"].get("texture") != "local_32":
            raise ValueError(f"Missing local texture metrics in {path}")
        checked = check_scores(data, args.label)
        results = {key: compare(data["rows"], key) for key in data["rows"][0]}
        output[case] = dict(verified=checked, origins=results, inputs=data["inputs"])
        for key, entry in results.items():
            a, b = (entry["all"]["means"][name] for name in ("S", "R"))
            print(
                case,
                key,
                checked,
                *(
                    f"{metric} {a[metric]:.3f} → {b[metric]:.3f}"
                    for metric in ("initial", "passed", "before", "after", "detail_error", "psnr")
                ),
            )
    write(args.summary, dict(label=args.label, dataset=dataset.name, cases=output))


if __name__ == "__main__":
    main()
