"""Check function-preserving transformer growth and spatial tiling on both native code shapes."""

import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from field_v1 import Adapted
from field_v2 import destinations, initialize
from interface import Plan


def test(source: str, growth: int, copies: int, spatial: bool, trained: int | None) -> None:
    """Compare an enlarged renderer with a random parent or an actual trained decoder."""
    width = 384 if trained is not None else 64
    depth = 4 if trained is not None else 2
    settings = dict(
        kind="window", condition=True, middle=192 if trained else 32, fine=96 if trained else 16
    )
    if spatial:
        settings["field_width"] = 32
    if trained is not None:
        parent = Plan(9998, source, "parent", initial=trained, architecture="field_v1").build()
    else:
        parent = Adapted(source, width=width, depth=depth, **settings)
    plan = Plan(
        9999,
        source,
        "growth",
        architecture="field_v2",
        network=dict(width=width * growth, depth=depth * copies, **settings),
    )
    model = plan.build(False)
    initialize(model, parent.state_dict(), plan)
    count = 24 if source == "h3" else 32
    pixels = (128, 176) if trained else (256, 416)
    shape = (1, count, *(size // model.stride for size in pixels))
    codes = torch.randn(shape).contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        parent.eval().to(memory_format=torch.channels_last)
        model.eval().to(memory_format=torch.channels_last)
        actual, expected = model.decode(codes), parent.decode(codes)
        error = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=0.00025, atol=0.00025)
        if not trained:
            tiled = model.decode(codes, core=128, destination="cpu")
            torch.testing.assert_close(tiled, expected, rtol=0.00025, atol=0.00025)
    if not trained:
        model.decode(codes).square().mean().backward()
        for parameter in model.parameters():
            assert parameter.grad is not None and parameter.grad.isfinite().all()
        if growth == 2:
            left, right = model.trunk[0].project.weight.grad.chunk(2, 0)
            assert (left - right).abs().max().item() > 0
        for index, (_, extra) in enumerate(destinations(depth, depth * copies)):
            if extra:
                assert model.trunk[index].reduce.weight.grad.abs().max().item() > 0
    print(source, growth, copies, spatial, trained, "max error", error, flush=True)


def main() -> None:
    torch.manual_seed(76152)
    torch.set_num_threads(6)
    for source, parent in (("h3", 44), ("flux", 45)):
        for growth, copies, spatial in ((2, 1, False), (2, 2, True), (1, 3, True)):
            test(source, growth, copies, spatial, None)
        if "--trained" in sys.argv:
            test(source, 2, 2, False, parent)


if __name__ == "__main__":
    main()
