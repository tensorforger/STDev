"""Two matched seeds of the AR9 Imagenette probe against the archived 0133 model."""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.vae.model import verify_file
from stdev.pipelines.vae.paired import PairedClock
from stdev.pipelines.vae.selection import rgb_model, selection, write_json
from stdev.training.run_paths import training_run_paths

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
import common
import train as protocol
from metrics import Evaluator, prepare_reference

MANIFESTS = {
    common.TRAIN: "30dd143961d157c446402dc947f9f444f05e66e1bb5c856457c9b60b4b0d7da1",
    common.VALIDATION: "5e92bf39b42f66b56cdf352aeb59e69884c1a52d1bc14fcf4c1ab5c3f41b201c",
}


@torch.no_grad()
def prepare(name: str, model: torch.nn.Module, smoke: bool) -> dict:
    """Encode all views, standardizing each channel from training means alone."""
    for folder, checksum in MANIFESTS.items():
        verify_file(folder / "manifest.json", checksum)

    def codes(folder: Path) -> torch.Tensor:
        """All [N,32,16,16] raw FP32 means for this split, in view-major order."""
        images = common.pixels(folder).reshape(-1, 128, 128, 3)
        limit = min(256, len(images)) if smoke else len(images)
        values = torch.cat(
            [
                common.encode(model, common.rgb(images[start : start + 64]))
                for start in range(0, limit, 64)
            ]
        )
        if not values.isfinite().all() or len(values) != limit:
            raise ValueError(f"Bad posterior in {folder}")
        if smoke:
            values = values.repeat((len(images) + limit - 1) // limit, 1, 1, 1)[: len(images)]
        return values

    train = codes(common.TRAIN)
    deviation, center = torch.std_mean(train, (0, 2, 3), keepdim=True)
    if deviation.min() <= 0:
        raise ValueError("Degenerate posterior")
    tokens = common.pack((train - center) / deviation).bfloat16()
    del train
    return dict(
        vae=name,
        train=tokens,
        validation=codes(common.VALIDATION),
        center=center,
        deviation=deviation,
    )


class CatchCodes(torch.nn.Module):
    """Retain the precise generated inputs used to score the teacher's final decode."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        self.values: list[torch.Tensor] = []

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,32,1,16,16] raw means to [B,3,128,128] unclipped RGB in [0,1] units."""
        self.values.append(latents.detach())
        return self.model.decode(latents)


class MatchedTraining(protocol.Training):
    """Keep the original short-test EMA from the same uninterrupted training trajectory."""

    def __init__(self, data: dict, smoke: bool) -> None:
        super().__init__(data)
        self.matched_steps = 64 if smoke else 15136
        self.matched_model: torch.nn.Module | None = None
        self.matched_draw = ""

    def advance(self, decay: float, warmup_steps: int) -> None:
        super().advance(decay, warmup_steps)
        if self.steps == self.matched_steps:
            self.matched_model = copy.deepcopy(self.ema.ema_model)
            self.matched_draw = self.fingerprint()


def log_metrics(writer: SummaryWriter, point: dict, steps: int) -> None:
    for key in ("fid", "kid", "class_accuracy", "nearest_cosine", "above_09", "boundary_ratio"):
        writer.add_scalar(f"imagenette/{key}", point[key], steps)
    for split, levels in point.get("velocity_mse", {}).items():
        for level, value in levels.items():
            writer.add_scalar(f"velocity/{split}_{level}", value, steps)
    writer.flush()


def compare(clock: PairedClock, root: Path) -> None:
    """Record paired differences only if seeds, initializations, draws and steps match."""
    comparisons = []
    for seed in range(910, 910 + clock.count // 2):
        baseline, candidate = [
            json.loads((root / f"{label}_{seed}" / "metrics.json").read_text())
            for label in ("0133", "production")
        ]
        for key in ("seed", "initial_sha256", "parameters", "batch", "ema", "sampling_seed"):
            if baseline[key] != candidate[key]:
                raise ValueError(f"Mismatched {key}")
        if baseline["matched"]["draw"] != candidate["matched"]["draw"]:
            raise ValueError("Mismatched short screen draws")
        for first, second in zip(baseline["points"], candidate["points"], strict=True):
            for key in ("steps", "draw", "minute", "training_seconds"):
                if first[key] != second[key]:
                    raise ValueError(f"Mismatched {key}")
            comparisons.append(
                dict(
                    seed=seed,
                    minute=first["minute"],
                    steps=first["steps"],
                    reference_fid=first["fid"],
                    production_fid=second["fid"],
                    delta_fid=second["fid"] - first["fid"],
                    delta_kid=second["kid"] - first["kid"],
                    delta_accuracy=second["class_accuracy"] - first["class_accuracy"],
                    delta_boundary=second["boundary_ratio"] - first["boundary_ratio"],
                )
            )
    write_json(root / "paired.json", dict(comparisons=comparisons))
    print(
        "Paired",
        [row for row in comparisons if row["minute"] == comparisons[-1]["minute"]],
        flush=True,
    )


def run(rgb_run: str, name: str, smoke: bool) -> None:
    clock = PairedClock()
    paths = training_run_paths(name)
    paths.create()
    seed = 910 + clock.rank // 2
    protocol.SEED = seed
    label = "production" if clock.rank % 2 else "0133"
    parent = selection(rgb_run if label == "production" else "0133")
    identifier = f"{label}_{seed}"
    output = paths.benchmarks / identifier
    output.mkdir(exist_ok=True, parents=True)
    writer = SummaryWriter(str(paths.tensorboard / identifier))
    if clock.rank == 0:
        prepare_reference()
    clock.exchange("reference")
    model = rgb_model(parent).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    evaluator = Evaluator()
    started = time.monotonic()
    data = prepare(identifier, model, smoke)
    print("Encoded", identifier, time.monotonic() - started, flush=True)
    images = paths.benchmarks / "images"
    baseline = protocol.evaluate(data, model, evaluator, output, images, 0, smoke)
    log_metrics(writer, baseline, 0)
    print("Roundtrip", identifier, baseline["fid"], flush=True)
    trainer = MatchedTraining(data, smoke)
    initial = trainer.weight_hash()
    clock.exchange("initial", check=initial)
    record = dict(
        name=identifier,
        parent=parent,
        smoke=smoke,
        seed=seed,
        initial_sha256=initial,
        parameters=sum(p.numel() for p in trainer.model.parameters()),
        batch=common.BATCH,
        ema=protocol.EMA,
        euler_steps=common.STEPS,
        sampling_seed=810,
        guidance=None,
        hff=None,
        roundtrip=baseline,
        points=[],
        center=data["center"].flatten().tolist(),
        deviation=data["deviation"].flatten().tolist(),
        manifests={folder.parent.name: checksum for folder, checksum in MANIFESTS.items()},
    )
    minutes = common.MINUTES[:2] if smoke else common.MINUTES
    for stage, minute in enumerate(minutes, start=1):
        trainer.segment(clock, stage, smoke)
        if trainer.matched_model is not None:
            clock.exchange("matched", check=trainer.matched_draw)
            matched = output / "matched"
            matched.mkdir(exist_ok=True)
            result = protocol.evaluate(
                data, model, evaluator, matched, matched, 5, smoke, trainer.matched_model
            )
            result.update(steps=trainer.matched_steps, draw=trainer.matched_draw)
            record["matched"] = result
            archived = common.RESULTS / "quick" / "0133" / "metrics.json"
            if not smoke and seed == 910 and archived.is_file():
                control = json.loads(archived.read_text())
                record["matched"]["archive_draw_match"] = (
                    initial == control["initial_sha256"] and trainer.matched_draw == control["draw"]
                )
            print("Matched", identifier, trainer.matched_steps, result["fid"], flush=True)
            writer.add_scalar("matched/fid", result["fid"], trainer.matched_steps)
            trainer.matched_model = None
        last = minute == minutes[-1]
        decoder = CatchCodes(model) if last else model
        point = protocol.evaluate(
            data, decoder, evaluator, output, images, minute, smoke, trainer.ema.ema_model
        )
        point.update(
            minute=minute,
            steps=trainer.steps,
            samples_seen=trainer.steps * common.BATCH,
            training_seconds=trainer.seconds,
            draw=trainer.fingerprint(),
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        )
        if last:
            torch.save(trainer.ema.state_dict(), output / "dit_ema.pt")
            torch.save(torch.cat(decoder.values).cpu(), output / "generated_codes.pt")
        record["points"].append(point)
        write_json(output / "metrics.json", record)
        log_metrics(writer, point, trainer.steps)
        print(
            "Evaluation", identifier, minute, trainer.steps, point["fid"], point["kid"], flush=True
        )
        clock.exchange(f"metrics/{minute}")
    writer.close()
    trainer.graph.reset()
    if clock.rank == 0:
        compare(clock, paths.benchmarks)
        if not smoke:
            paths.training_done.write_text(name + "\n")
    clock.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-run", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.rgb_run, args.run_name, args.smoke)


if __name__ == "__main__":
    main()
