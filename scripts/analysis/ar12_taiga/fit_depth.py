"""Select two-call WiT block sequences on screened photos, preserving the full-frame context."""

import argparse
import json
import sys
from pathlib import Path

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.depth import calibrate
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).parent))
from check_readout import load, pairs

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "depth"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("--start", type=int, default=384)
    parser.add_argument("--fit", type=int, default=16)
    parser.add_argument("--check", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--minimum", type=int, default=8)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=114205)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = load(args.number, "model")
    if not isinstance(model, Transport) or model.readout != "medium":
        raise ValueError("Use a trained Medium flow")
    frames = pairs(model.source, args.start, args.fit + args.check, torch.device("cpu"))[2]
    records = calibrate(model, frames, args.fit, args.minimum, args.size, args.batch, args.seed)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    name = f"run_{args.number:04d}_{args.fit}_{args.check}_{args.size}.json"
    path = OUTPUT / name
    values = dict(source=model.source, settings=vars(args), records=records)
    path.write_text(json.dumps(values, allow_nan=False, indent=2) + "\n")
    print(path, records, flush=True)


if __name__ == "__main__":
    main()
