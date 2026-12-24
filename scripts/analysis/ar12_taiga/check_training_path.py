"""Verify Taiga recipe dependencies against the original run manifests and fitted weights."""

import json
import shlex
import sys
from dataclasses import asdict
from pathlib import Path

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_path import PHASE, dependencies, inputs, preparation, render


def main() -> None:
    numbers = sorted(int(path.stem[4:]) for path in (PHASE / "runs").glob("run_*.py"))
    checked = 0
    plans = dependencies(numbers)
    seen = set()
    for plan in plans:
        for role, number, checkpoint in inputs(plan):
            if number not in seen:
                raise ValueError((plan.number, role, number))
        if plan.number in seen:
            raise ValueError("Duplicated prerequisite")
        seen.add(plan.number)
        for command in preparation(plan):
            interpreter, flag, filename, *_ = shlex.split(command)
            assert (
                interpreter == "python" and flag == "-I" and (REPOSITORY_ROOT / filename).is_file()
            )
        actual = plan.output() / "plan.json"
        if actual.is_file():
            assert json.loads(actual.read_bytes()) == asdict(plan), plan.name
            checked += 1
    assert seen == set(numbers)
    for requested, expected in [
        ([106, 112], [56, 78, 106, 112]),
        ([115], [59, 83, 115]),
        ([62], [28, 44, 62]),
        ([94], [60, 94]),
        ([67], [7, 19, 47, 67]),
        ([86, 87], [32, 86, 33, 87]),
    ]:
        path = dependencies(requested)
        assert [p.number for p in path] == expected
        summary = render(path, {p.name: p.name for p in path if p.number in requested})
        assert summary.count(" --smoke") == len(expected)
        assert summary.count("TRAINING_TIME_LIMIT=") == len(expected)
    print(f"{len(numbers)} plans checked, {checked} matched on-disk manifests")


if __name__ == "__main__":
    main()
