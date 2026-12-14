"""Verify aligned augmentation decisions and unchanged matte targets against the fixed crop stream."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(PHASE))
from cues import extend
from interface import MixedCrops

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "augmentation"


def audit(name: str, batches: int, prototype: bool) -> None:
    if prototype:
        assert re.fullmatch(r"[a-z_]+", name)
        script = DEV_DIRECTORY / "ar10_rgba" / (name + ".py")
    else:
        assert re.fullmatch(r"[0-9]{4}", name)
        script = PHASE / "runs" / f"run_{name}.py"
    run = load_run(script)
    config = sys.modules[type(run).__module__]
    settings = config.SEED, config.BATCH, config.OPAQUE
    control = iter(MixedCrops(*settings))
    dataset = getattr(config, "AugmentedCrops", MixedCrops)
    variant = iter(dataset(*settings, config.HIDDEN_RANDOM))
    policy = getattr(config, "FILL_POLICY", "random")
    alpha = hashlib.sha256()
    changed = 0
    count = 0
    hidden = 0
    area = 0
    seen = 0
    for _ in range(batches):
        (source, valid), (inputs, labels) = next(control), next(variant)
        np.testing.assert_array_equal(valid, labels)
        np.testing.assert_array_equal(source[: config.OPAQUE], inputs[: config.OPAQUE])
        np.testing.assert_array_equal(source[:, :, :, 3], inputs[:, :, :, 3])
        alpha.update(source[:, :, :, 3].tobytes())
        for i in range(config.OPAQUE, config.BATCH):
            x = source[i]
            y = inputs[i]
            empty = x[:, :, 3] == 0
            delta = np.any(x[:, :, :3] != y[:, :, :3], axis=-1)
            count += 1
            if np.any(delta):
                changed += 1
            hidden += int(np.sum(delta & empty))
            area += int(np.sum(empty))
            seen += int(np.sum(delta & ~empty))
            if policy == "photograph":
                assert (
                    config.FROZEN
                    and config.PERCEPTUAL == "none"
                    and hasattr(config, "TAGS")
                    and "alpha_l1" in config.TAGS
                )
                if delta.any():
                    np.testing.assert_array_equal(
                        y[:, :, :3], inputs[(i - config.OPAQUE) % config.OPAQUE, :, :, :3]
                    )
            else:
                assert not np.any(delta & ~empty)
                if delta.any():
                    if policy == "extend":
                        np.testing.assert_array_equal(y, extend(x))
                    elif policy == "random":
                        assert (y[empty, :3] == y[empty, :3][0]).all()
                    else:
                        raise ValueError(policy)
    assert 0 < changed <= count
    report = dict(
        name=name,
        policy=policy,
        images=count,
        altered=changed,
        hidden_changed=hidden,
        hidden=area,
        visible_changed=seen,
        alpha=alpha.hexdigest(),
        batches=batches,
    )
    print(json.dumps(report), flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (name + ".json")).write_text(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--batches", type=int, default=128)
    parser.add_argument("--prototype", action="store_true")
    args = parser.parse_args()
    for name in args.models:
        audit(name, args.batches, args.prototype)


if __name__ == "__main__":
    main()
