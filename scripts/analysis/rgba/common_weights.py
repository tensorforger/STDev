"""Audit which parameters are actually shared at initialization or at a trained checkpoint."""

import argparse
import hashlib
import json
import re
import sys

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, research_run_directory

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "common"


def describe(tensor: torch.Tensor) -> dict:
    """Describe arbitrary CPU state without rounding or converting the stored dtype."""
    return dict(
        shape=list(tensor.shape),
        count=tensor.numel(),
        dtype=str(tensor.dtype),
        sha256=hashlib.sha256(
            tensor.detach().flatten().contiguous().view(torch.uint8).numpy()
        ).hexdigest(),
    )


def tensors(name: str, step: str, prefix: int | None = None, truncate: bool = False) -> dict:
    """Map named state tensors to their exact byte signatures."""
    assert re.fullmatch(r"[0-9]{4}|ar09", name)
    if name == "ar09":
        checkpoint = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
        state = {
            "rgb." + k: v
            for k, v in torch.load(
                checkpoint, map_location="cpu", weights_only=True, mmap=True
            ).items()
        }
    elif step == "initial":
        run = load_run(PHASE / "runs" / f"run_{name}.py")
        source = sys.modules[type(run).__module__]
        torch.manual_seed(source.SEED)
        torch.empty((), dtype=torch.int64).random_()
        state = source.TransparentKVAE(pretrained=True).state_dict()
    else:
        path = research_run_directory("ar10_rgba", "run_" + name) / "checkpoints" / (step + ".pt")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if prefix is not None:
        assert step == "initial" and prefix > 0
        projection = state["alpha.from_code.0.weight"]
        width = projection.shape[1]
        assert width >= prefix
        if truncate:
            assert width > prefix
        else:
            assert torch.count_nonzero(projection[:, prefix:]) == 0, (
                "added decoder inputs must start at zero"
            )
        state["alpha.from_code.0.weight"] = projection[:, :prefix]
        for key in ("alpha.to_code.2.weight", "alpha.to_code.2.bias"):
            mean, logvar = state[key].chunk(2, dim=0)
            assert mean.shape[0] == width
            state[key] = torch.cat([mean[:prefix], logvar[:prefix]])
    return {k: describe(v) for k, v in state.items()}


def compare(base: dict, candidate: dict) -> dict:
    """Separate structural changes from changed initialization of same-shaped layers."""
    shared = sorted(set(base) & set(candidate))
    reshaped = [k for k in shared if base[k]["shape"] != candidate[k]["shape"]]
    modified = [k for k in shared if k not in reshaped and base[k] != candidate[k]]
    counts = {}
    for label, starts in (("rgb", ("rgb.",)), ("alpha", ("alpha.",)), ("all", ("",))):
        keys = [k for k in shared if k.startswith(starts) and k not in reshaped]
        counts[label] = dict(
            common=sum(base[k]["count"] for k in keys),
            different=sum(base[k]["count"] for k in keys if k in modified),
            tensors=len(keys),
            changed=len(set(keys) & set(modified)),
        )
    return dict(
        counts=counts,
        removed=sorted(set(base) - set(candidate)),
        added=sorted(set(candidate) - set(base)),
        reshaped=reshaped,
        modified=modified,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--step", choices=("initial", "matched", "model"), default="initial")
    parser.add_argument("--require", choices=("rgb", "alpha", "common"))
    parser.add_argument("--prefix", type=int)
    parser.add_argument(
        "--truncate-reference",
        action="store_true",
        help="Compare a narrower student against the first coordinates of a wider parent.",
    )
    args = parser.parse_args()
    assert not args.truncate_reference or args.prefix is not None
    torch.set_num_threads(4)
    baseline = tensors(args.reference, args.step, args.prefix, args.truncate_reference)
    OUT.mkdir(exist_ok=True, parents=True)
    for name in args.models:
        record = compare(baseline, tensors(name, args.step, args.prefix))
        item = record["counts"]
        print(
            args.step,
            name,
            "against",
            args.reference,
            "different / common RGB, alpha",
            *[f"{item[k]['different']}/{item[k]['common']}" for k in ("rgb", "alpha")],
            "added / removed / reshaped",
            *[len(record[k]) for k in ("added", "removed", "reshaped")],
            "first differences",
            record["modified"][:4],
            flush=True,
        )
        record.update(name=name, reference=args.reference, step=args.step)
        suffix = "" if args.prefix is None else "-prefix" + str(args.prefix)
        record["prefix"] = args.prefix
        record["truncate_reference"] = args.truncate_reference
        if args.truncate_reference:
            suffix += "-truncated"
        (OUT / f"{name}_vs_{args.reference}_{args.step}{suffix}.json").write_text(
            json.dumps(record, indent=2)
        )
        if args.require:
            key = "all" if args.require == "common" else args.require
            assert item[key]["common"] > 0 and item[key]["different"] == 0
            if args.require != "common":
                assert not any(
                    k.startswith(key + ".")
                    for category in ("added", "removed", "reshaped")
                    for k in record[category]
                )


if __name__ == "__main__":
    main()
