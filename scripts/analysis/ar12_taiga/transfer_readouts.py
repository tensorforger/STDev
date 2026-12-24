"""Exchange raw codes and RGB renderers to localize a failed decoder transfer."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).parent))
from full_reference import build, measure
from noise_response import load

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/transfer"
FIRST = 576
COUNT = 37
SEED = 2981


def middle(values: Tensor, stride: int) -> Tensor:
    """Centered 384-pixel window of [B,C,1024/s,1024/s] maps at stride s."""
    return values[..., 320 // stride : 704 // stride, 320 // stride : 704 // stride].contiguous(
        memory_format=torch.channels_last
    )


def steps(model: Transport, frame: Tensor, target: Tensor, noise: Tensor) -> tuple[dict, dict]:
    """Make the first denoised estimate and full prediction from the same noise.

    args:
        frame: [1,C,1024/s,1024/s] native clean means at stride s in BF16
        target: [1,32,48,48] raw clean Ay means in FP32
        noise: [1,32,48,48] standard normal FP32
    returns:
        states: raw [1,32,48,48] predictions before, after one and after four calls
        scores: errors of the central [1,32,32,32] fields on the same target
    """
    base = middle(model.base(frame), 8)
    shared = model.guidance(middle(model.context(frame), 16))
    std = model.std.float()
    center, scale = model.center.float(), model.scale.float()
    start = base.float() * scale + center
    first = []

    def predict(state: Tensor, time: Tensor) -> Tensor:
        """State [1,32,48,48] and noise fraction [1] to matching velocity in FP32."""
        velocity = model.velocity(state, time, base, shared)
        if not first:
            first.append(start + (state - velocity) * std * scale)
        return velocity

    output = model.sample(base, shared, noise, predict=predict)
    states = dict(base=start, first=first[0], final=output)
    scores = dict(residual_std=float(std.mean()))
    for key, codes in states.items():
        error = (codes - target)[:, :, 8:-8, 8:-8]
        scores[key + "_rms"] = float(error.square().mean().sqrt())
        scores[key + "_normalized"] = float((error / (std * scale)).square().mean().sqrt())
    return states, scores


def render(model: Transport, codes: Tensor) -> Tensor:
    """Raw [1,32,48,48] to the inner [1,3,256,256] byte-rounded FP32 unit RGB crop."""
    values = codes.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    rgb = model.rgb(values)[:, :, 64:-64, 64:-64].float()
    return ((rgb + 1) * 127.5).round().clamp(0, 255) / 255


def summarize(batches: dict) -> dict:
    """Paired image summaries with one sample standard error."""
    result = {}
    for name, rows in batches.items():
        measurements = {}
        for key in rows[0]:
            values = np.array([row[key] for row in rows])
            if not np.isfinite(values).all():
                raise ValueError((name, key))
            measurements[key] = dict(
                mean=float(values.mean()), se=float(values.std(ddof=1) / math.sqrt(len(rows)))
            )
        result[name] = measurements
    return result


def origins_for(index: int, mode: str) -> dict[str, tuple[int, str]]:
    """Describe an ordered set of matched predictions on the same training crops."""
    if mode == "trajectory":
        return dict(
            matched=(52 + index, "initial"),
            fit=(98 + index, "initial"),
            halfway=(98 + index, "minute_0030"),
            velocity=(98 + index, "model"),
            updated=(100 + index, "minute_0030"),
            both=(100 + index, "model"),
        )
    if mode in ("lower", "higher"):
        base = (208 if mode == "lower" else 210) + index
        return dict(
            velocity=(98 + index, "minute_0030"),
            both=(base + 4, "model"),
            fit=(98 + index, "initial"),
            direct=(base, "model"),
        )
    if mode == "donor":
        return dict(
            velocity=(98 + index, "model"),
            both=(100 + index, "model"),
            fit=(196 + index, "initial"),
            direct=(196 + index, "model"),
        )
    raise ValueError(mode)


@torch.inference_mode()
def run(source: str, count: int, mode: str = "donor") -> dict:
    """Use the first-shard training checks, excluding all 512 fit and 64 calibration rows."""
    root = TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k"
    items = json.loads((root / "index.json").read_bytes())
    if any([0, i] not in items for i in range(FIRST, FIRST + count)):
        raise ValueError("Require screened training examples")
    if (
        len({json.loads((root / f"{k}_000.json").read_bytes())["sha256"] for k in (source, "ay")})
        != 1
    ):
        raise ValueError("Paired data mismatch")
    native = np.load(root / f"{source}_000.npy", mmap_mode="r")
    raw = np.load(root / "ay_000.npy", mmap_mode="r")
    rgb = np.load(TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k/000.npy", mmap_mode="r")
    index = 0 if source == "h3" else 1
    origins = origins_for(index, mode)
    trajectory = mode == "trajectory"
    decoders = {k: load(*v) for k, v in origins.items()}
    for _, model in decoders.items():
        if (
            not isinstance(model, Transport)
            or model.source != source
            or model.native_skip
            or model.readout != "high"
        ):
            raise ValueError("Expected one High decoder without native skip")
        if (model.calls, model.noise, model.correction, model.shift) != (4, 1.0, 0.55, 1.25):
            raise ValueError("Sampler changed")
    aligned = [("velocity", "both"), ("fit", "direct")]
    if trajectory:
        aligned = [("fit", name) for name in ("halfway", "velocity", "updated", "both")]
        for name in ("fit", "matched", "halfway"):
            for k, v in decoders["velocity"].rgb.state_dict().items():
                torch.testing.assert_close(v, decoders[name].rgb.state_dict()[k], atol=0, rtol=0)
    for a, b in aligned:
        for field, value in decoders[a].align.state_dict().items():
            torch.testing.assert_close(value, decoders[b].align.state_dict()[field], atol=0, rtol=0)
    network = build(torch.device("cpu"))
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    outputs = defaultdict(list)
    for index in range(FIRST, FIRST + count):
        frame = torch.tensor(native[index : index + 1], dtype=torch.bfloat16).contiguous(
            memory_format=torch.channels_last
        )
        target = middle(torch.tensor(raw[index : index + 1], dtype=torch.float32), 8)
        truth = (
            torch.tensor(rgb[index : index + 1, 384:640, 384:640], dtype=torch.float32).movedim(
                -1, 1
            )
            / 255
        )
        noise = torch.randn(1, 32, 48, 48, generator=generator)
        states = {"target": target}
        for name, model in decoders.items():
            fields, scores = steps(model, frame, target, noise)
            outputs["code_" + name].append(scores)
            states[name] = fields["final"]
            if trajectory or name in ("both", "direct"):
                states[name + "_first"] = fields["first"]
                states[name + "_base"] = fields["base"]
        images = {}
        for name, codes in states.items():
            if trajectory:
                own = name.split("_")[0]
                if own not in ("both", "updated"):
                    own = "velocity"
                for head in dict.fromkeys(("velocity", own)):
                    images[name + "/" + head] = render(decoders[head], codes)
                continue
            for head in ("velocity", "both", "direct"):
                if name in ("both_base", "direct_base") and head != "velocity":
                    continue
                if name.endswith("_first") and not name.startswith(head):
                    continue
                if name in ("velocity", "fit") and head != "velocity":
                    continue
                images[name + "/" + head] = render(decoders[head], codes)
        batch = torch.cat(list(images.values()))
        values = measure(batch, truth.expand_as(batch), network)
        values["psnr"] = -10 * (batch - truth).square().mean((1, 2, 3)).log10()
        for j, key in enumerate(images):
            outputs[key].append({k: float(v[j]) for k, v in values.items()})
        if (index - FIRST) % 8 == 0:
            print("Image", index, flush=True)
    for field in () if trajectory else ("target", "direct", "both"):
        for head in ("both", "velocity"):
            before = outputs[field + "/direct"]
            after = outputs[field + "/" + head]
            outputs[field + "/delta_" + head] = [
                {k: y[k] - x[k] for k in x} for x, y in zip(before, after, strict=True)
            ]
    return dict(
        source=source,
        mode=mode,
        first=FIRST,
        count=count,
        seed=SEED,
        origins=origins,
        summary=summarize(outputs),
        rows=outputs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument(
        "--mode", choices=("donor", "trajectory", "lower", "higher"), default="donor"
    )
    parser.add_argument("--count", type=int, default=COUNT, choices=range(2, COUNT + 1))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run(args.source, args.count, args.mode)
    for name, values in result["summary"].items():
        print(name, *(f"{field} {r['mean']:.5f}" for field, r in values.items()))
    if args.write:
        if args.count != COUNT:
            parser.error("Publish the complete probe")
        OUTPUT.mkdir(exist_ok=True, parents=True)
        suffix = "" if args.mode == "donor" else "_" + args.mode
        (OUTPUT / f"readouts{suffix}_{args.source}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
