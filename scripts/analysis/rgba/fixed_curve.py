"""Audit an AR10 control which changes the opacity transform while sharing every parameter."""

import argparse
import json
import sys
from pathlib import Path

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, research_run_directory

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
sys.path.insert(0, str(Path(__file__).parent))
from companding import check, transform
from interface import MixedCrops
from structure import module
from width import digest


@torch.inference_mode()
def measure(name: str) -> None:
    config = module(name)
    source = module(config.SOURCE_MODEL)
    assert config.SECONDS == 0 and config.EXTRA == source.EXTRA
    assert config.SPLIT and config.FROZEN and config.ENCODER_FLOW == config.DECODER_FLOW == "none"
    checkpoint = (
        research_run_directory("ar10_rgba", "run_" + config.SOURCE_MODEL)
        / "checkpoints"
        / "model.pt"
    )
    assert digest(checkpoint) == config.SOURCE_HASH
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    reference = source.TransparentKVAE().eval().to(memory_format=torch.channels_last)
    model = config.Run().build().eval().to(memory_format=torch.channels_last)
    reference.load_state_dict(state, strict=True)
    model.load_state_dict(state, strict=True)
    assert not any(p.requires_grad for p in model.parameters())
    assert all(
        torch.equal(value, reference.state_dict()[key]) for key, value in model.state_dict().items()
    )
    x = torch.linspace(-1, 1, 100001)
    assert torch.equal(config.to_gray(x), transform(x, config.CURVE, False))
    assert torch.equal(config.to_alpha(x), transform(x, config.CURVE, True))
    real = next(iter(MixedCrops(241, 6, 2)))[0]
    batch = torch.from_numpy(real[:, 64:128, 64:192].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
    batch[1, 3] = -1
    z, log = model.posterior(batch)
    clean = batch.clone()
    clean[:, 3:] = transform(batch[:, 3:], config.CURVE, False)
    expected, spread = reference.posterior(clean)
    assert torch.equal(z, expected) and torch.equal(log, spread)
    reconstructed = model.reconstruct(z)
    comparison = reference.reconstruct(expected)
    comparison[:, 3:] = transform(comparison[:, 3:], config.CURVE, True)
    assert torch.equal(reconstructed, comparison)
    record = dict(
        name=name,
        parent=config.SOURCE_MODEL,
        weights=config.SOURCE_HASH,
        curve=config.CURVE,
        exact=True,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    output = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "fixed_curve"
    output.mkdir(exist_ok=True, parents=True)
    (output / (name + ".json")).write_text(json.dumps(record, indent=2))
    print(record, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(9)
    check()
    for name in args.names:
        measure(name)


if __name__ == "__main__":
    main()
