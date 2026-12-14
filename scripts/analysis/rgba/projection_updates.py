"""Audit learned projection changes and preservation of the original full 32-channel paths."""

import argparse
import hashlib
import json
import re
import sys

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "projection_updates"


def audit(name: str, smoke: bool) -> None:
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    config = sys.modules[type(experiment).__module__]
    torch.manual_seed(config.SEED)
    assert config.PROJECTION and config.FROZEN and config.PREVIOUS == "0133"
    reference = config.TransparentKVAE(pretrained=True).eval()
    base = reference.state_dict()
    directory = experiment.directory(smoke)
    path = directory / "checkpoints"
    stages = ["model"] if smoke else ["matched", "model"]
    records = {}
    for stage in stages:
        file = path / (stage + ".pt")
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        trained = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        assert base.keys() == trained.keys()
        groups = {
            "alpha.encoder.0.": [],
            "alpha.decoder.1.": [],
            "alpha.encoder.1.": [],
            "alpha.decoder.0.": [],
        }
        detail = {}
        for key, value in trained.items():
            original = base[key]
            if key.startswith("rgb."):
                assert torch.equal(value, original)
                continue
            group = next(prefix for prefix in groups if key.startswith(prefix))
            delta = value - original
            assert delta.isfinite().all()
            groups[group].append(
                [float(delta.square().sum()), value.numel(), int(bool(delta.count_nonzero()))]
            )
            if group in ("alpha.encoder.1.", "alpha.decoder.0."):
                assert delta.count_nonzero(), key
                detail[key] = dict(
                    rms=float(delta.square().mean().sqrt()),
                    maximum=float(delta.abs().max()),
                    relative=float(delta.norm() / original.norm())
                    if original.count_nonzero()
                    else None,
                )
        changes = {}
        for label, items in groups.items():
            total = sum(x[1] for x in items)
            assert total > 0
            changed = sum(x[2] for x in items)
            assert changed > 0
            changes[label] = dict(
                parameters=total,
                tensors=len(items),
                changed=changed,
                rms=(sum(x[0] for x in items) / total) ** 0.5,
            )
        assert (
            changes["alpha.encoder.0."]["parameters"] + changes["alpha.decoder.1."]["parameters"]
            == 85568323
        )
        kernel = trained["alpha.decoder.0.linear.weight"]
        center = kernel.shape[-1] // 2
        item = kernel[:, :, center, center]
        encoder = trained["alpha.encoder.1.mean.linear.weight"][:, :, 0, 0]
        s = torch.linalg.svdvals(encoder @ item)
        records[stage] = dict(
            weights=digest, groups=changes, projection=detail, forward_singular=s.tolist()
        )
        print(
            name,
            stage,
            [x["changed"] for x in changes.values()],
            len(detail),
            round(float(s.min()), 4),
            round(float(s.max()), 4),
            flush=True,
        )
    target = DEV_DIRECTORY / "ar10_rgba" / "smoke_projection" if smoke else OUT
    target.mkdir(exist_ok=True, parents=True)
    (target / (name + ".json")).write_text(json.dumps(records, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5)
    for name in args.names:
        audit(name, args.smoke)


if __name__ == "__main__":
    main()
