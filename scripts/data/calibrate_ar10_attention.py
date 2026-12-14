"""Fit raw feature expansions at the two remaining local attention layers for pruning."""

import argparse
import json
import sys
from pathlib import Path

import torch

from stdev.paths import RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY, research_run_directory

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from calibrate_ar10_gray import signature, sources
from calibrate_ar10_hidden import Stats
from calibrate_ar10_trunk import DESTINATION as TRUNK
from interface import LocalKVAE

DESTINATION = TRAINING_DATA_DIRECTORY / "ar10_gray_attention_0133"


@torch.inference_mode()
def measure(smoke: bool) -> None:
    torch.set_num_threads(13)
    torch.manual_seed(9003)
    checkpoint = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    previous = torch.load(TRUNK / "maps.pt", map_location="cpu", weights_only=True)
    metadata = json.loads((TRUNK / "manifest.json").read_text())
    alpha, manifest = sources()
    assert previous["weights"] == signature(checkpoint)
    assert previous["source"] == manifest["alpha"]
    assert signature(TRUNK / "maps.pt") == metadata["sha256"]
    path = DESTINATION / "attention.pt"
    if smoke:
        alpha = alpha[:4]
    else:
        assert not path.exists()
    model = LocalKVAE().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    stats = {key: Stats(512, "cpu") for key in ("encoder", "decoder")}
    handles = [
        getattr(model, key).mid.attn_1.register_forward_pre_hook(item.inputs)
        for key, item in stats.items()
    ]
    for values in alpha.split(4):
        pixels = (
            (values.float() / 127.5 - 1)
            .expand(-1, 3, -1, -1)
            .contiguous(memory_format=torch.channels_last)
        )
        means, _ = model.posterior(pixels)
        x = model.decoder.conv_in(means)
        output = model.decoder.mid(x, zq=means)
        assert output.isfinite().all()
    for handle in handles:
        handle.remove()
    result = {}
    for key, item in stats.items():
        assert item.count == len(alpha) * 256
        moment = item.moment / item.count
        moment.diagonal().add_(moment.diagonal().mean() * 1e-6)
        maps = {}
        for factor, group in previous["groups"][key + "512"].items():
            indices = group["indices"]
            rows = moment[indices]
            lift = torch.linalg.solve(rows[:, indices], rows).T
            lift[indices] = torch.eye(len(indices), dtype=moment.dtype)
            error = float((moment - lift @ rows).trace() / moment.trace())
            assert 0 <= error <= 1 and lift.isfinite().all()
            maps[factor] = dict(indices=indices, lift=lift.float().contiguous(), error=error)
            print(key, factor, round(error, 7), flush=True)
        result[key] = maps
    if not smoke:
        DESTINATION.mkdir(exist_ok=True, parents=True)
        record = dict(
            weights=previous["weights"],
            source=previous["source"],
            trunk=metadata["sha256"],
            maps=result,
        )
        torch.save(record, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        key = dict(
            weights=previous["weights"],
            source=previous["source"],
            trunk=metadata["sha256"],
            sha256=signature(path),
            count=len(alpha),
            seed=9003,
        )
        (DESTINATION / "manifest.json").write_text(json.dumps(key, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    measure(args.smoke)


if __name__ == "__main__":
    main()
