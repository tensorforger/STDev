"""Measure how much RGB velocity error varies with the independent padding noise."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "alpha"))
from flow import pack
from padding_study import BASE, OUT, REF, UPDATES, PaddedRGB, dit, model_for
from probe import encode, identity, source

RESULTS = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "padding_variance"


def record_for(
    policy: str, seed: int, width: int, multiple: int, extended: bool
) -> tuple[Path, dict, dict]:
    """Resolve the EMA and the measured validation MSE for the requested control."""
    if extended:
        folder = OUT / "dit_padding" / str(seed) / f"w{width}-{policy}-1-2-4"
    elif policy == "rgb":
        folder = REF / str(seed) / "full"
    elif policy in ("full", "mask"):
        suffix = "diffuse" if policy == "full" else policy
        folder = OUT / "padded_training" / str(seed) / f"padded16-{suffix}"
    else:
        folder = OUT / "dit_padding" / str(seed) / f"w384-{policy}-1"
    result = json.loads((folder / "metrics.json").read_text())
    key = str(UPDATES * multiple)
    point = result["training"]["points"]
    if "matched" in point:
        assert multiple == 1
        metrics = result["results"]["matched"]
        snapshot = point["matched"]
    else:
        mode = {"inert": "clamped", "mask": "clamped", "input": "analytic"}.get(policy, "default")
        metrics = result["results"][key][mode]
        snapshot = point[key]
    assert snapshot["steps"] == UPDATES * multiple
    return folder / snapshot["ema_file"], result["data"], metrics


@torch.inference_mode()
def prepare(seed: int, smoke: bool) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return fixed [N,64,128] clean bf16 RGB training-scale tokens and [N] classes."""
    folder = BENCHMARK_DATA_DIRECTORY / "ar09_imagenette_128"
    data, classes = source(folder, False)
    _, stats, _ = record_for("rgb", seed, 384, 1, False)
    assert identity(folder / "manifest.json") == stats["test_sha256"]
    model = PaddedRGB(16).eval().requires_grad_(False)
    raw = encode(model, data, 48)[:, :32]
    center = torch.tensor(stats["center"], device="cuda")[None, :, None, None]
    scale = torch.tensor(stats["scale"], device="cuda")[None, :, None, None]
    tokens = pack((raw - center) / scale).bfloat16()
    index = torch.randperm(len(classes), generator=torch.Generator().manual_seed(411))[
        : 128 if smoke else 1024
    ].cuda()
    return tokens[index].float(), classes[index], stats


def prediction(model: nn.Module, x: torch.Tensor, t: float, labels: torch.Tensor) -> torch.Tensor:
    """[N,64,D] states at scalar noise ratio t to [N,64,D] predicted velocities."""
    outputs = []
    with torch.autocast("cuda", torch.bfloat16):
        for part, y in zip(x.split(128), labels.split(128), strict=True):
            outputs.append(model(part, torch.full((len(y),), t, device="cuda"), y))
    return torch.cat(outputs)


def levels(
    model: nn.Module, clean: torch.Tensor, labels: torch.Tensor, policy: str, count: int
) -> dict:
    """Resample the side noise holding [N,64,128] clean RGB, RGB noise and classes fixed."""
    noise = torch.randn(
        clean.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(412)
    )
    target = noise - clean
    shape = (*noise.shape[:2], 64)
    results = {}
    for t in (0.2, 0.5, 0.8):
        x = clean.lerp(noise, t)
        batch_error = []
        side = []
        color = []
        padded = torch.cat((x, torch.zeros(shape, device="cuda")), dim=-1)
        clamped = prediction(model, x if policy == "rgb" else padded, t, labels)[:, :, :BASE]
        for draw in range(count):
            if policy in ("rgb", "mask", "inert"):
                color.append(clamped)
                batch_error.append((clamped - target).square().mean())
                continue
            extra = torch.randn(
                shape,
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(449 + draw),
            )
            both = torch.cat((x, extra * t), -1)
            velocity = prediction(model, both, t, labels)
            color.append(velocity[:, :, :BASE])
            batch_error.append((color[-1] - target).square().mean())
            side.append((velocity[:, :, BASE:] - extra).square().mean())
        draws = torch.stack(color)
        variance = draws.var(dim=0).mean()
        total = torch.stack(batch_error).mean()
        intrinsic = (draws.mean(0) - target).square().mean() - variance / count
        assert abs(float(total - intrinsic - variance)) < 2e-6
        results[str(t)] = dict(
            total=float(total),
            first=float(batch_error[0]),
            resampled=float(variance),
            conditional=float(intrinsic),
            clamped=float((clamped - target).square().mean()),
            side=float(torch.stack(side).mean()) if side and policy != "input" else None,
        )
    return results


def norms(model: nn.Module) -> dict:
    """Summarize input and output magnitudes per transmitted coordinate."""
    inputs = model.patch.weight.detach()
    outputs = model.output.weight.detach().T
    if inputs.size(1) <= BASE:
        return {}

    def ratio(matrix: torch.Tensor) -> float:
        """Ratio of side and color RMS for an input or transposed output [W,192] projection."""
        return float(
            matrix[:, BASE:].square().mean().sqrt() / matrix[:, :BASE].square().mean().sqrt()
        )

    return dict(input_ratio=ratio(inputs), output_ratio=ratio(outputs))


@torch.inference_mode()
def run(
    policies: list[str],
    seed: int,
    width: int,
    multiples: list[int],
    extended: bool,
    smoke: bool,
    draws: int,
) -> None:
    dit.WIDTH = width
    dit.HEADS = width // 64
    clean, labels, baseline = prepare(910, smoke)
    directory = RESULTS / str(seed)
    directory.mkdir(exist_ok=True, parents=True)
    for multiple in multiples:
        for policy in policies:
            path, statistics, scores = record_for(policy, seed, width, multiple, extended)
            for key in ("test_sha256", "train_sha256"):
                assert statistics[key] == baseline[key]
            for key in ("center", "scale"):
                torch.testing.assert_close(
                    torch.tensor(statistics[key][:32]),
                    torch.tensor(baseline[key]),
                    atol=1e-6,
                    rtol=0.0,
                )
            model = model_for(BASE if policy == "rgb" else BASE + 64, seed).cuda().eval()
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            points = levels(model, clean, labels, policy, draws)
            if not smoke:
                for t, point in points.items():
                    expected = scores["denoising"][t]["first32"]
                    assert abs(point["first"] - expected) < 1e-5, (
                        policy,
                        t,
                        point["first"],
                        expected,
                    )
            record = dict(
                policy=policy,
                width=width,
                seed=seed,
                weights=identity(path),
                draws=draws,
                updates=UPDATES * multiple,
                validation=len(labels),
                smoke=smoke,
                extended=extended,
                levels=points,
                norms=norms(model),
            )
            tag = (
                f"{width}-{policy}-{multiple}"
                + ("-long" if extended else "")
                + ("-smoke" if smoke else "")
            )
            (directory / (tag + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False))
            print(tag, record["norms"], points["0.5"], flush=True)
            del model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "policies", nargs="+", choices=("rgb", "mask", "full", "inert", "input", "light", "medium")
    )
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--multiples", type=int, nargs="+", default=[1])
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--draws", type=int, default=8)
    args = parser.parse_args()
    assert args.draws > 1 and (
        args.extended or (args.width == 384 and args.multiples == [1] and args.seed == 910)
    )
    run(args.policies, args.seed, args.width, args.multiples, args.extended, args.smoke, args.draws)


if __name__ == "__main__":
    main()
