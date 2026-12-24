"""Check the stride-16 token adapter against the native encoder's patch order."""

import argparse
from pathlib import Path

import torch
from torch import Tensor

from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.taiga import TaigaDecoder


def rejected(decoder: TaigaDecoder, codes: Tensor, size: tuple[int, int] | None) -> None:
    """Reject a malformed [B,N,D] sequence or mismatched [B,D,h,w] grid."""
    try:
        decoder.unpack(codes, size)
    except ValueError:
        return
    raise AssertionError((codes.shape, size))


@torch.inference_mode()
def check(path: Path) -> None:
    decoder = TaigaDecoder(path, device="cpu", dtype=torch.float32)
    for height, width in [(160, 208), (288, 160), (1024, 1024)]:
        native = torch.randn(2, decoder.channels, height // decoder.stride, width // decoder.stride)
        for precision in (torch.float32, torch.bfloat16):
            dense = decoder.normalize(native).to(precision)
            grid = Flux2VAE.patchify_latents(dense) if decoder.source == "flux" else dense
            tokens = grid.flatten(2).transpose(1, 2)
            size = (height, width)
            for result in (
                decoder.unpack(grid),
                decoder.unpack(tokens, size),
                decoder.unpack(tokens.contiguous(), size, on_cpu=True),
            ):
                assert result.is_contiguous()
                torch.testing.assert_close(result, dense.float(), rtol=0, atol=0)
            rejected(decoder, tokens, None)
            rejected(decoder, tokens[:, :-1], size)
            rejected(decoder, tokens[:, :, :-1], size)
            rejected(decoder, grid, (height + 16, width))
            rejected(decoder, grid, (height + 1, width))
            rejected(decoder, tokens.int(), size)
            rejected(decoder, tokens[:0], size)
            rejected(decoder, native[:, :, None], size)
        print(decoder.source, (height, width), tuple(tokens.shape), "exact", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(8015)
    for file in args.packages:
        check(file)
