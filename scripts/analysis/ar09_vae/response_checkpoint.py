"""Save a separate local variance-restored research checkpoint after the two sampling checks."""

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from response_controls import BASE, ROOT, TRIALS, digest, load, read, state, weights, write_json
from response_variance import restore_variance

OUTPUTS = ("encoder.conv_out.weight", "encoder.conv_out.bias")


@torch.inference_mode()
def save(name: str, source: torch.nn.Module) -> None:
    """Verify the two log variance slices against their measured in-memory counterparts."""
    sample = read(ROOT / "sampling" / f"{name}.json")
    crops = read(ROOT / "restore_variance.json")
    original = weights(name)
    assert sample["weights"] == crops["records"][name]["weights"] == digest(original)
    assert sample["source"] == crops["weights"] == digest(weights(BASE))
    assert len(sample["names"]) == 1000
    data = state(name)
    expected = load(name)
    restore_variance(expected, source)
    correct = expected.state_dict()
    assert data.keys() == correct.keys()
    different = [k for k in data if not torch.equal(data[k], correct[k])]
    assert set(different) == set(OUTPUTS)
    parent = source.state_dict()
    for key in OUTPUTS:
        assert data[key].shape[0] == 64
        assert torch.equal(data[key][:32], correct[key][:32])
        assert torch.equal(correct[key][32:], parent[key][32:])
    path = original.with_name("model_restored_variance.pt")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=original.parent) as staging:
            temporary = Path(staging) / path.name
            torch.save(correct, temporary)
            check = torch.load(temporary, weights_only=True, map_location="cpu", mmap=True)
            assert all(torch.equal(value, check[key]) for key, value in correct.items())
            path.hardlink_to(temporary)
    assert path.is_file() and not path.is_symlink() and not path.samefile(original)
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert saved.keys() == data.keys()
    assert all(torch.equal(value, saved[key]) for key, value in correct.items())
    model = load(name)
    model.load_state_dict(saved, strict=True)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in correct.items())
    assert digest(original) == sample["weights"]
    report = dict(
        name=name,
        original=sample["weights"],
        variance_source=sample["source"],
        file=path.name,
        sha256=digest(path),
        replaced=OUTPUTS,
        channels=[32, 64],
        method="0133 variance projection on tuned features",
        sample=sample["quality"],
        psnr=sample["comparisons"],
    )
    write_json(ROOT / "sampling" / f"restored_{name}.json", report)
    print(name, path.name, report["sha256"], report["sample"]["patch_fid"], flush=True)


if __name__ == "__main__":
    parent = load(BASE)
    for name in TRIALS[1:]:
        save(name, parent)
