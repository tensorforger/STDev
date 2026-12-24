"""Verify the optional native encoder and the standalone decoder on non-square inputs."""

import argparse
from pathlib import Path

import torch

from stdev.vaes.taiga import TaigaVAE, read_metadata
from stdev.weights import weight_path


@torch.inference_mode()
def check(path: Path, device: str) -> None:
    source = read_metadata(path)["source"]
    native = weight_path("h3_vae" if source == "h3" else "flux2_vae").parent
    wrapper = TaigaVAE(path, native, device=device)
    decoder = wrapper.decoder
    if hasattr(wrapper.native.model, "decoder") or any(
        p.requires_grad for p in wrapper.parameters()
    ):
        raise AssertionError("The native decoder should be absent and all parameters frozen")
    for height, width in ((160, 224), (336, 272)):
        true = torch.rand(1, 3, height, width, device=device)
        means = wrapper.encode(true)
        assert means.shape == (
            1,
            decoder.channels,
            1,
            height // decoder.stride,
            width // decoder.stride,
        )
        assert means.isfinite().all() and means.dtype == torch.float32
        torch.manual_seed(992)
        result = wrapper.decode(means)
        expected = decoder.decode(means.squeeze(2), seed=992)
        assert (
            result.shape == true.shape and result.isfinite().all() and result.dtype == torch.float32
        )
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        if device == "cuda":
            graph = decoder.capture(means.squeeze(2))
            actual = graph(means.squeeze(2), seed=992)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            del graph
        print(source, decoder.effort, device, tuple(means.shape), tuple(result.shape), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("packages", type=Path, nargs="+")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(8)
    for path in args.packages:
        check(path, args.device)


if __name__ == "__main__":
    main()
