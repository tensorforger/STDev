"""Generate shared guided targets with the same Gaussian starts as student training."""

import os

import numpy as np
import torch
import torch.distributed as dist

from stdev.pipelines.ayvae.translator import ROOT, align, batch, pairs, restore, run, sample


@torch.inference_mode()
def generate(rank: int, count: int) -> None:
    model, stats = restore(run("flow") / "final.safetensors")
    targets = np.load(ROOT / "targets.npy", mmap_mode="r+")
    conditions = np.load(ROOT / "conditions.npy")
    data = pairs()
    for i in range(rank, count, 8):
        source = batch(data, [i])[:, :32]
        noise = torch.randn(
            source.shape,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(7361 + i),
        )
        hff, flag, guidance = torch.tensor(conditions[i : i + 1], device="cuda").T
        residual = sample(model, source, align(source, stats), noise, hff, flag.bool(), guidance)
        targets[i] = residual[0].half().cpu().numpy()
    targets.flush()


def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 8
    count = 2176
    if not rank:
        rng = np.random.default_rng(345)
        measured = np.stack([np.load(ROOT / f"pairs{i}_hff.npy") for i in range(8)], 1).flatten()[
            :count
        ]
        choice = rng.random(count)
        mask = choice < 0.9
        hff = np.where(choice < 0.45, measured, rng.random(count))
        guidance = 1 + mask * (rng.random(count) < 0.5) * rng.random(count)
        np.save(ROOT / "conditions.npy", np.stack([hff, mask, guidance], 1).astype(np.float32))
        np.lib.format.open_memmap(ROOT / "targets.npy", "w+", np.float16, (count, 32, 128, 128))
    dist.barrier()
    generate(rank, count)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
