"""Fixed-example Taiga component ablation on the AR12 round-eight base model."""

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import MODELS_DIRECTORY, RESEARCH_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
QUESTION = "q013_taiga_components"
ROOT = RESEARCH_OUTPUTS_DIRECTORY / QUESTION
sys.path.insert(0, str(PHASE))

from bounded_v1 import BoundedMixture
from distribution_v1 import MEASUREMENTS, DistributionUpdate
from interface import Plan
from multiscale_v1 import FrameBatch, Stage
from reconstruction_v1 import save, signature
from warmup_v1 import prewarm_all

ARMS = ("joint", "translator", "decoder", "translator_fast")
SOURCES = ("h3", "flux")
STEPS = 5600


@dataclass(frozen=True)
class MatchedPlan(Plan):
    """Restrict trainable weights while retaining the exact four-call forward pass."""

    arm: str = "joint"

    @property
    def name(self) -> str:
        return f"{self.source}_{self.arm}"

    def output(self, smoke: bool = False) -> Path:
        return ROOT / self.name

    def build(self, initialize: bool = True) -> nn.Module:
        model = super().build(initialize)
        if initialize:
            if self.arm.startswith("translator"):
                model.rgb.requires_grad_(False)
            elif self.arm == "decoder":
                model.predictor.requires_grad_(False)
                model.gradient_calls = 0
            elif self.arm != "joint":
                raise ValueError(self.arm)
        return model


def matched_plan(source: str, arm: str) -> MatchedPlan:
    """Use the same pretrained predictor, alignment, RGB weights, loss and mix."""
    number = 56 + SOURCES.index(source)
    options = asdict(load_run(PHASE / "runs" / f"run_{number:04d}.py").plan)
    if arm == "translator_fast":
        options["rate"] = 2e-5
    return MatchedPlan(**options, arm=arm)


class AuditedStage(Stage):
    """Fingerprint every consumed crop, origin and native full-frame code in order."""

    def load(self, destination: FrameBatch | None = None) -> FrameBatch:
        """Transfer one uint8 RGB / FP16 code / int64 index batch in FrameBatch layout."""
        if destination is None:
            self.digest = hashlib.sha256()
        else:
            self.jobs[self.position].result()
            for tensor in self.buffers[self.position]:
                self.digest.update(tensor.numpy())
        return super().load(destination)


class AuditedMixture(BoundedMixture):
    stage_type = AuditedStage


def fingerprints(runner: DistributionUpdate) -> dict[str, str]:
    return {
        "translator": signature(runner.model.predictor),
        "decoder": signature(runner.model.rgb),
        "alignment": signature(runner.model.align),
        "critic": signature(runner.critic),
    }


def random_state() -> str:
    return hashlib.sha256(torch.cuda.get_rng_state().numpy()).hexdigest()


def train(plan: MatchedPlan, steps: int) -> None:
    """Use zero-rate capture checks followed by a shared update-index schedule."""
    if steps % 8 or steps < 24:
        raise ValueError(steps)
    torch.manual_seed(plan.seed)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    folder = plan.output()
    (folder / "checkpoints").mkdir(exist_ok=True, parents=True)
    if (folder / "checkpoints" / "model.safetensors").exists():
        raise FileExistsError(folder)
    (folder / "plan.json").write_text(json.dumps(dict(plan=asdict(plan), steps=steps), indent=2))
    data = AuditedMixture(plan)
    runner = DistributionUpdate(plan)
    initial = fingerprints(runner)
    active = sum(p.numel() for p in runner.model.parameters() if p.requires_grad)
    print(plan.name, steps, active, initial, flush=True)
    graphs = prewarm_all(runner, data)
    initial_rng = random_state()
    order = hashlib.sha256()
    torch.cuda.synchronize()
    start = time.monotonic()
    trace = []
    measurements = torch.zeros(len(MEASUREMENTS), device="cuda")
    count = 0
    pixels = 0
    measured = 0
    for step in range(0, steps, 8):
        rate = runner.schedule(step, step / steps)
        indices = data.sample(8)
        order.update(bytes(indices))
        for index in indices:
            metrics = graphs[index].execute()
            measurements.add_(metrics)
            size = data.sizes[index]
            pixels += size.batch * size.crop_height * size.crop_width
            count += size.batch
            measured += 1
        runner.average.update(runner.model)
        torch.cuda.synchronize()
        completed = step + 8
        if completed in (8, 24, steps) or completed % 400 == 0:
            values = dict(zip(MEASUREMENTS, (measurements / measured).tolist(), strict=True))
            if not all(map(math.isfinite, values.values())) or values["norm"] <= 0:
                raise FloatingPointError(values)
            record = dict(steps=completed, seconds=time.monotonic() - start, lr=rate, **values)
            print(json.dumps(record), flush=True)
            trace.append(record)
            if completed == 24:
                (folder / "preflight.json").write_text(
                    json.dumps(
                        dict(initial=initial, initial_rng=initial_rng, trace=trace, active=active),
                        indent=2,
                    )
                )
            measurements.zero_()
            measured = 0
    seconds = time.monotonic() - start
    final_rng = random_state()
    breakdown = data.close()
    final = fingerprints(runner)
    expected = {"critic"}
    if plan.arm != "decoder":
        expected.add("translator")
    if not plan.arm.startswith("translator"):
        expected.add("decoder")
    if {key for key in initial if initial[key] != final[key]} != expected:
        raise RuntimeError((initial, final, expected))
    if sum(breakdown["samples_per_source"].values()) != count:
        raise RuntimeError((count, breakdown))
    summary = dict(
        seconds=seconds,
        steps=steps,
        samples=count,
        pixels=pixels,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        initial=initial,
        final=final,
        initial_rng=initial_rng,
        final_rng=final_rng,
        active=active,
        trace=trace,
        order=order.hexdigest(),
        inputs={stage.size.label: stage.digest.hexdigest() for stage in data.stages},
        **breakdown,
    )
    save(runner.model, plan, folder, "model", steps)
    (folder / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Verified", plan.name, count, seconds, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        train(matched_plan(args.source, args.arm), args.steps)
