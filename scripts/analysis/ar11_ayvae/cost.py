"""Charge shared training ancestors once when comparing AR11 model families."""

import argparse
import json
from dataclasses import dataclass
from functools import cache

from stdev.paths import RESEARCH_OUTPUTS_DIRECTORY

ROOT = RESEARCH_OUTPUTS_DIRECTORY / "ar11_ayvae"
PRUNED = {"0005": "0001", "0007": "0001"}


@dataclass(frozen=True)
class Stage:
    run: str
    checkpoint: str = "model"

    def __post_init__(self) -> None:
        if len(self.run) != 4 or not self.run.isdecimal():
            raise ValueError(f"Expected a four digit run ID, got {self.run}")
        if self.checkpoint not in (
            "model",
            "minute_02",
            "minute_05",
            "minute_15",
            "minute_20",
            "minute_25",
            "minute_27",
        ):
            raise ValueError(self.checkpoint)

    @property
    def seconds(self) -> float:
        if self.checkpoint == "model":
            return training(self.run)["history"][-1]["seconds"]
        if self.checkpoint in training(self.run).get("milestones", {}):
            return training(self.run)["milestones"][self.checkpoint]["seconds"]
        if self.checkpoint not in ("minute_05", "minute_15"):
            raise ValueError(f"No recorded milestone for {self.run} at {self.checkpoint}")
        checkpoint = ROOT / f"run_{self.run}" / "checkpoints" / f"{self.checkpoint}.safetensors"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        return int(self.checkpoint[-2:]) * 60

    @property
    def query_bounds(self) -> tuple[int, int]:
        record = training(self.run)
        count = record.get("teacher_evaluations", 0)
        if self.checkpoint == "model" or not count:
            return count, count
        if self.checkpoint in record.get("milestones", {}):
            count = record["milestones"][self.checkpoint]["teacher_evaluations"]
            return count, count
        history = record["history"]
        lower = max([row["step"] for row in history if row["seconds"] < self.seconds] + [0])
        upper = min(row["step"] for row in history if row["seconds"] >= self.seconds)
        reuse = record.get("reuse", 1)
        queries, remainder = divmod(count, (history[-1]["step"] + reuse - 1) // reuse)
        if remainder:
            raise ValueError(f"Nonuniform teacher cost for {self.run}")
        return tuple((step + reuse - 1) // reuse * queries for step in (lower, upper))

    @property
    def verification_calls(self) -> int:
        """Count timed graph checks separately from draws used to supervise students."""
        record = training(self.run)
        if record.get("schedule") == "sequential" and self.checkpoint == "minute_05":
            return 0
        if record.get("schedule") == "transfer_rf" and self.checkpoint != "model":
            if not record["milestones"][self.checkpoint]["distill"]:
                return 0
        return record.get("verification_evaluations", 0)


@cache
def training(run: str) -> dict:
    record = json.loads((ROOT / f"run_{run}" / "train.json").read_text())
    if record["history"][-1]["seconds"] < 1800:
        raise ValueError(f"Short training clock on {run}")
    return record


def dependencies(run: str) -> list[Stage]:
    record = training(run)
    parents = []
    if run in PRUNED:
        parents.append(Stage(PRUNED[run]))
    for key in ("parent", "paired_parent", "real_score_parent"):
        if record.get(key):
            parents.append(
                Stage(record[key].removeprefix("run_"), record.get(key + "_weights", "model"))
            )
    return parents


def cost(requested: list[Stage]) -> dict:
    stages: dict[str, Stage] = {}

    def add(stage: Stage, path: tuple[str, ...]) -> float:
        if stage.run in path:
            raise ValueError(f"Dependency cycle through {stage.run}")
        if stage.run not in stages or stages[stage.run].seconds < stage.seconds:
            stages[stage.run] = stage
        ancestors = [add(parent, path + (stage.run,)) for parent in dependencies(stage.run)]
        return stage.seconds + max(ancestors, default=0.0)

    span = max(add(stage, ()) for stage in requested)
    bounds = [stage.query_bounds for stage in stages.values()]
    return dict(
        stages={key: stage.checkpoint for key, stage in sorted(stages.items())},
        training_gpu_minutes=sum(stage.seconds for stage in stages.values()) / 60,
        unlimited_gpu_critical_minutes=span / 60,
        warmup_gpu_minutes=sum(training(run)["warmup_seconds"] for run in stages) / 60,
        teacher_evaluations_min=sum(low for low, _ in bounds),
        teacher_evaluations_max=sum(high for _, high in bounds),
        verification_evaluations=sum(stage.verification_calls for stage in stages.values()),
    )


def parse(value: str) -> Stage:
    run, _, minute = value.partition("@")
    return Stage(run, f"minute_{int(minute):02d}" if minute else "model")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example for a family with one early checkpoint: 0009@5 0012 0014. Dependencies still charge their actual parents.",
    )
    parser.add_argument("models", nargs="+", type=parse)
    args = parser.parse_args()
    print(json.dumps(cost(args.models), indent=2))


if __name__ == "__main__":
    main()
