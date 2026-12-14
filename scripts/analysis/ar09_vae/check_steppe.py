"""Numerical parity check including trained-like nonzero modulation and relative bias."""

import sys

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.flux2 import model as production


def main() -> None:
    torch.manual_seed(42)

    torch.set_num_threads(4)
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0020.py")
    module = sys.modules[type(run).__module__]
    for shifted in [False, True]:
        port = module.TransformerBlock(192, shifted)
        native = production.TransformerBlock(
            production.ModelConfig(width=192, mlp_hidden=768, condition_dim=1), shifted
        )
        with torch.no_grad():
            for p in (native.modulation[1].weight, native.modulation[1].bias, native.relative_bias):
                p.normal_(0, 0.2)
        port.load_state_dict(native.state_dict())
        x = torch.randn(2, 16, 24, 192, requires_grad=True)
        t = torch.ones(2, 1)
        y1 = port(x, t)
        y2 = native(x, t)
        g1 = torch.autograd.grad(y1.square().sum(), x)[0]
        g2 = torch.autograd.grad(y2.square().sum(), x)[0]
        print(
            "shift",
            shifted,
            "max forward error",
            float((y1 - y2).detach().abs().max()),
            "gradient error",
            float((g1 - g2).abs().max()),
        )
        torch.testing.assert_close(y1, y2, atol=0, rtol=0)
        torch.testing.assert_close(g1, g2, atol=0, rtol=0)


@torch.no_grad()
def check_video_spatial() -> None:
    """Compare AR08 spatial attention on complete windows and check non-wrapping boundaries."""
    from stdev.pipelines.h3_video import model as video

    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0024.py")
    module = sys.modules[type(run).__module__]
    for shifted in [False, True]:
        port = module.TransformerBlock(192, shifted)
        native = video.TransformerBlock(video.ModelConfig(width=192, depth=4), shifted, False)
        state = native.state_dict()
        for key in list(port.state_dict()):
            if not key.startswith("modulation."):
                port.state_dict()[key].copy_(state[key])
        x = torch.randn(2, 24, 32, 192)
        actual = port._attention(x)
        reference = native._attention(x)
        interior = (slice(None), slice(4, -4), slice(4, -4)) if shifted else (slice(None),)
        difference = (actual[interior] - reference[interior]).abs().max()
        print("AR08 spatial shift", shifted, "max complete-window error", float(difference))
        torch.testing.assert_close(actual[interior], reference[interior], atol=1e-6, rtol=1e-5)
        x[:, 0] += 10
        torch.testing.assert_close(actual[:, -1], port._attention(x)[:, -1], atol=0, rtol=0)
        if shifted:
            assert not torch.equal(reference[:, -1], native._attention(x)[:, -1])


if __name__ == "__main__":
    main()
    check_video_spatial()
