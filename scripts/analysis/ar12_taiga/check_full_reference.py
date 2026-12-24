"""Check AlexNet and block color parity against the existing VAE roundtrip protocol."""

import sys
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
sys.path.insert(0, str(root.parents[1] / "benchmarks"))
from full_reference import build, label, measure, partition
from stratify import contrast
from vae_roundtrip import color_shift


@torch.inference_mode()
def main() -> None:
    """Exercise identity, ordering, odd batch sizes and signed paired errors."""
    for count in [1, 2, 3, 4, 7, 16]:
        start = 0
        for index in range(count):
            begin, end = partition(index, count)
            assert start == begin < end
            start = end
        assert start == 1000
    assert (
        label("flux", 115, "model", dict(calls=3, shift=5 / 6), False)
        == "run_0115_model_bfloat16_calls3_shift0.8333333333333334_optimized_graph_917"
    )
    assert (
        label("h3", 136, "ema", {}, True) == "run_0136_ema_bfloat16_context_rgb_optimized_graph_917"
    )
    torch.set_num_threads(5)
    torch.manual_seed(5678)
    net = build(torch.device("cpu"))
    known = torch.randint(0, 256, (5, 3, 128, 192)).float() / 255
    image = known.clone()
    image[1:] = (known[1:] + torch.arange(1, 5).reshape(4, 1, 1, 1) / 50).clamp_max(1)
    rows = measure(image, known, net)
    torch.testing.assert_close(rows["color_shift_32"], color_shift(image, known), rtol=0, atol=0)
    direct = net(image, known, normalize=True).flatten()
    torch.testing.assert_close(rows["alex_lpips"], direct, rtol=1e-5, atol=1e-7)
    for value in rows.values():
        assert value.shape == (5,) and abs(value[0]) < 1e-7 and value[1:].min() > 0
        x = value.numpy().astype(np.float64)
        z = contrast(x, np.zeros_like(x))
        assert z["improved"] == 0.8 and z["delta"] < 0 and z["se"] > 0
        print(x, z, flush=True)
    try:
        measure(image[:, :, :127], known[:, :, :127], net)
    except ValueError:
        return
    raise AssertionError("Incomplete blocks")


if __name__ == "__main__":
    main()
