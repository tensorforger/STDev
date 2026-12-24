"""Check tiled global conditioning on packaged direct decoders and rectangular CPU inputs."""

import argparse
from pathlib import Path

import torch

from stdev.vaes.taiga import TaigaDecoder


@torch.inference_mode()
def check(path: Path) -> float:
    """Compare the whole frame against host-resident 128-pixel cores and exercise invalid settings."""
    decoder = TaigaDecoder(path, device="cpu", dtype=torch.float32)
    if decoder.metadata["architecture"] != "direct":
        raise ValueError(path)
    maximum = 0.0
    for batch, height, width in ((2, 160, 272), (1, 80, 112), (1, 368, 288)):
        codes = torch.randn(
            batch, decoder.channels, height // decoder.stride, width // decoder.stride
        )
        saved = codes.clone()
        reference = decoder.decode(codes)
        tiled = decoder.decode(codes, core=128, offload_state=True)
        torch.testing.assert_close(codes, saved, rtol=0, atol=0)
        torch.testing.assert_close(tiled, reference, rtol=5e-5, atol=2e-5)
        maximum = max(maximum, (tiled - reference).abs().max().item())
    for options in (
        dict(offload_state=True),
        dict(offload_tokens=True, core=128),
        dict(offload_state=True, core=128, token_group=2),
        dict(offload_state=True, core=128, noise=codes),
        dict(offload_state=True, core=128, pin_tokens=True),
    ):
        try:
            decoder.decode(codes, **options)
        except ValueError:
            continue
        raise AssertionError(options)
    return maximum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(147)
    for path in args.packages:
        print(path.stem, check(path), flush=True)


if __name__ == "__main__":
    main()
