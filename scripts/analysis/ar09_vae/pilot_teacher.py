"""Cache local teacher posterior means on the scratch distillation pilot's exact training crops."""

import hashlib
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from decoder_inputs import weights_digest
from subspace_pilot import BATCH, INPUTS, N_TEST, STEPS, model_for

TEACHER = "0133"
LOCAL = INPUTS.with_name("pilot_local_0133.pt")


def identity(codes: torch.Tensor) -> str:
    """Hash a contiguous CPU view of raw [1216,32,16,16] posterior means."""
    assert (
        codes.shape == (STEPS + N_TEST, 32, 16, 16)
        and codes.dtype == torch.float32
        and codes.isfinite().all()
    )
    return hashlib.sha256(codes.contiguous().numpy()).hexdigest()


def targets(source: dict, name: str) -> tuple[torch.Tensor, str]:
    """Get matching [1216,32,16,16] training and diagnostic targets and their digest."""
    if name == "kvae":
        return source["raw"], identity(source["raw"])
    assert name == TEACHER
    record = torch.load(LOCAL, map_location="cpu", weights_only=True, mmap=True)
    assert record["weights"] == weights_digest(name)
    assert record["source"] == source["signature"] and record["reference"] == identity(
        source["raw"]
    )
    assert record["codes"] == identity(record["target"])
    return record["target"], record["codes"]


@torch.inference_mode()
def prepare() -> None:
    start = time.monotonic()
    assert not torch.cuda.is_available()
    source = torch.load(INPUTS, map_location="cpu", weights_only=True, mmap=True)
    original = source["raw"]
    values = source["images"]
    assert values.shape == (STEPS * BATCH + N_TEST, 3, 128, 128)
    selected = torch.cat([values[:-N_TEST:BATCH], values[-N_TEST:]]).contiguous(
        memory_format=torch.channels_last
    )
    model = model_for(TEACHER, "cpu").requires_grad_(False)
    del model.decoder
    target = torch.cat([model.posterior(images)[0] for images in selected.split(8)])
    signature = identity(target)
    trial = model.posterior(selected[-3:])[0]
    torch.testing.assert_close(target[-3:], trial, atol=5e-5, rtol=5e-5)
    record = dict(
        source=source["signature"],
        weights=weights_digest(TEACHER),
        reference=identity(original),
        codes=signature,
        target=target,
    )
    temp = LOCAL.with_suffix(".tmp")
    torch.save(record, temp)
    temp.replace(LOCAL)
    check, _ = targets(source, TEACHER)
    assert torch.equal(target, check)
    print(
        "Batches, eval, target",
        STEPS,
        N_TEST,
        signature,
        "elapsed",
        round(time.monotonic() - start, 1),
        flush=True,
    )
    for part in (slice(None, STEPS), slice(STEPS, None)):
        x, y = original[part], target[part]
        mse = (x - y).square().mean()
        print(
            "raw RMS, local RMS, MSE",
            *(
                round(float(v), 6)
                for v in (x.square().mean().sqrt(), y.square().mean().sqrt(), mse)
            ),
        )


if __name__ == "__main__":
    prepare()
