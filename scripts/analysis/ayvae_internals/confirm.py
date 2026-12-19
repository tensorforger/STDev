"""Freeze the raw and spatial-mean checks. Repeat the entire EMA sweep on new images."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import PRIMARY, ablations, batches, load, write


def select() -> None:
    values = batches(PRIMARY / "full")
    assert len(values["rows"]) == 128
    _, heads, _ = ablations(values)
    entropy = np.load(PRIMARY / "attention_main.npz")
    h = entropy["metrics"][..., list(entropy["scalar_names"]).index("entropy")].mean(0).reshape(-1)
    flat = [name for name, level in zip(heads, h, strict=True) if level > 0.99]
    unresolved = [name for name, row in heads.items() if row["sim_low"] <= 0]
    negative = [name for name in unresolved if heads[name]["delta"] <= 0]
    smallest = sorted(heads, key=lambda name: heads[name]["delta"])[:8]
    largest = sorted(heads, key=lambda name: -heads[name]["delta"])[:8]
    controls = [
        "B03.H16",
        "B03.H17",
        "B08.H14",
        "B12.H07",
        "B19.H13",
        "B20.H06",
        "B24.H11",
        "B24.H03",
    ]
    sentinel = set(smallest + largest + controls)
    cases = dict(
        heads=list(heads),
        raw=sorted(sentinel),
        mean=sorted(set(unresolved + flat) | sentinel),
        unresolved=unresolved,
        negative=negative,
        largest=largest,
        smallest=smallest,
        groups={"flat22": flat, "bottom8": smallest, "negative": negative, "top8": largest},
    )
    assert len(flat) == 22 and negative
    path = PRIMARY / "selection.json"
    if path.exists():
        assert load(path) == cases
    else:
        write(path, cases)
    print("Frozen confirmation sizes", {k: len(v) for k, v in cases.items()})


if __name__ == "__main__":
    select()
