"""Measure steady-state training rates across the full area distribution."""

import sys
import time

import torch

from stdev.pipelines.ayvae.scaling import SHAPES, build, checkpoint_count, fake, prepare, update


def main() -> None:
    index = int(sys.argv[1])
    model, ema, optimizer = build(index)
    start = time.monotonic()
    prepare(model)
    print("warmup seconds", time.monotonic() - start, flush=True)
    count = int(sys.argv[2])
    start = time.monotonic()
    total = 0
    maximum = 0.0
    for step in range(count + 20):
        height, width = SHAPES[step % 20]
        tokens = height * width // 64
        model.checkpointed_blocks = checkpoint_count(index, tokens)
        before = time.monotonic()
        loss = fake(model, height, width)
        (loss / 4).backward()
        if step % 4 == 3:
            update(model, ema, optimizer)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - before
        if step < 20:
            print(
                step,
                tokens,
                round(elapsed, 4),
                round(torch.cuda.max_memory_allocated() / 2**30, 3),
                flush=True,
            )
            start = time.monotonic()
        else:
            total += tokens
            maximum = max(elapsed, maximum)
    duration = time.monotonic() - start
    print(
        "result",
        index,
        count / duration,
        total / duration,
        maximum,
        float(loss.detach()),
        torch.cuda.max_memory_allocated() / 2**30,
        flush=True,
    )


if __name__ == "__main__":
    main()
