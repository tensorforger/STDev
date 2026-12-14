"""Measure host and GPU time, check real optimizer updates and DDP agreement."""

import argparse
import time

import torch
import torch.distributed as distributed

from stdev.pipelines.vae.engine import Engine, aggregate, initialize, rank, world
from stdev.pipelines.vae.stages import add_arguments, build


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400)
    add_arguments(parser)
    args = parser.parse_args()
    initialize()
    with torch.cuda.stream(torch.cuda.Stream()):
        training = build(args, 0)
        engine = Engine(training)
        initial = [parameter.detach().clone() for parameter in training.model.parameters()]
        print("parameters", sum(tensor.numel() for tensor in initial), flush=True)
        engine.rate.fill_(training.rate)
        torch.cuda.synchronize()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
        if world() > 1:
            distributed.barrier()
        start = time.monotonic()
        events[0].record()
        for event in events[1:]:
            engine.step()
            event.record()
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        durations = torch.tensor(
            [left.elapsed_time(right) for left, right in zip(events, events[1:])], device="cuda"
        )
        maximum = aggregate(durations.clone(), distributed.ReduceOp.MAX)
        minimum = aggregate(durations.clone(), distributed.ReduceOp.MIN)
        stats = engine.statistics(seconds)
        differences = torch.stack(
            [
                (a - b.detach()).abs().max()
                for a, b in zip(initial, training.model.parameters(), strict=True)
            ]
        )
        if not (differences > 0).all():
            raise ValueError(
                [
                    name
                    for (name, _), change in zip(
                        training.model.named_parameters(), differences, strict=True
                    )
                    if change == 0
                ]
            )
        if world() > 1:
            comparison = torch.cat([p.detach().flatten() for p in training.model.parameters()])
            reference = comparison.clone()
            distributed.broadcast(reference, 0)
            torch.testing.assert_close(comparison, reference, atol=0, rtol=0)
        if rank() == 0:
            print(
                "seconds",
                seconds,
                "GPU fraction",
                durations.sum().item() / (seconds * 1000),
                "max ms",
                maximum.max().item(),
                "imbalance",
                (maximum / minimum).mean().item(),
                "max change",
                differences.max().item(),
                stats,
                flush=True,
            )
        engine.close()
    if world() > 1:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
