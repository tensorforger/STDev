"""Compare one-call transfer before and after adding the optional full-frame correction."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from stdev.paths import REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY
from stdev.pipelines.taiga.bridge import frame_statistics
from stdev.pipelines.taiga.streamed import decode_streamed
from stdev.vaes.taiga import build

sys.path[:0] = [str(Path(__file__).parent), str(REPOSITORY_ROOT / "scripts/pipelines/taiga")]
from adapt import description, restore
from base_descriptor import correct


@torch.inference_mode()
def check(initial: Path, corrected: Path) -> None:
    """Verify matching pretraining weights, full-grid statistics, crop context and host streaming."""
    before, after = (description(path) for path in (initial, corrected))
    if (
        before["network"] | {"frame_affine": True} != after["network"]
        or before["space"] != after["space"]
        or before["network"].get("frame_affine")
        or any(after["fit"][k] != v for k, v in before["fit"].items() if k.endswith("sha256"))
    ):
        raise ValueError("Expected paired local and corrected transfers")
    models = [
        restore(path).eval().to(memory_format=torch.channels_last) for path in (initial, corrected)
    ]
    original, trained = models
    state = trained.state_dict()
    previous = original.state_dict()
    assert set(state) - set(previous) == {"frame_affine.weight", "frame_affine.bias"}
    for key, value in previous.items():
        torch.testing.assert_close(value, state[key], atol=3e-7, rtol=1e-6)
    array = TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k" / f"{trained.source}_000.npy"
    stride = trained.stride
    h, w = 256 // stride, 320 // stride
    means = np.load(array, allow_pickle=False, mmap_mode="r")
    frame = torch.tensor(means[512:514, :, :h, :w], dtype=torch.float32).contiguous(
        memory_format=torch.channels_last
    )
    top, left = 64 // stride, 128 // stride
    crop = frame[:, :, top : top + 128 // stride, left : left + 128 // stride].contiguous(
        memory_format=torch.channels_last
    )
    origins = torch.tensor([[64, 128], [64, 128]])
    terms = trained.frame_affine(frame_statistics(frame))
    assert (terms - trained.frame_affine(frame_statistics(crop))).abs().max() > 0.01

    def adjust(layer: nn.Module, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
        """Apply the diagnostic's full-frame correction on [B,32*phases,H/s,W/s] packed bases."""
        params = torch.cat([terms, torch.zeros_like(terms[:, :32])], 1)
        return correct(out, params, True)

    hook = original.align.register_forward_hook(adjust)
    try:
        torch.manual_seed(2917)
        reference = original.decode_crop(crop, frame, origins)
        torch.manual_seed(2917)
        inferred = trained.decode_crop(crop, frame, origins)
        torch.testing.assert_close(inferred, reference, atol=1e-4, rtol=1e-4)
    finally:
        hook.remove()
    single = frame[:1]
    noise = trained.noise_for(single)
    packaged = build(dict(architecture="bridge", source=trained.source, network=after["network"]))
    packaged.eval().to(memory_format=torch.channels_last)
    packaged.load_state_dict(state, strict=True)
    single_result = trained.decode(single, noise=noise)
    torch.testing.assert_close(packaged.decode(single, noise=noise), single_result, atol=0, rtol=0)
    for host in (False, True):
        actual = decode_streamed(packaged, single, 128, "cpu", noise, group=2, host_state=host)
        torch.testing.assert_close(actual, single_result, atol=3e-4, rtol=3e-4)
        print(trained.source, host, float((actual - single_result).abs().max()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("corrected", type=Path)
    args = parser.parse_args()
    check(args.initial, args.corrected)
