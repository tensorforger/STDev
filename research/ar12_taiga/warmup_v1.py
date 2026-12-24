"""Release eager activation memory before allocating the private CUDA graph pool."""

import gc

import torch
from multiscale_v1 import Mixture
from multitrain_v1 import Capture
from reconstruction_v1 import signature
from reconstruction_v2 import Update


def prewarm_all(update: Update, data: Mixture) -> list[Capture]:
    """Check zero-rate eager values for every shape, capture, then replay in both orders."""
    order = sorted(
        range(len(data.sizes)),
        key=lambda index: (
            data.sizes[index].batch * data.sizes[index].crop_height * data.sizes[index].crop_width
        ),
        reverse=True,
    )
    frozen = [signature(module) for module in update.modules]
    buffers = {}
    expected = {}
    for index in order:
        stage = data.stages[index]
        current = stage.load()
        buffers[index] = current
        for _ in range(3):
            metrics = update.step(current)
        if not torch.isfinite(metrics).all():
            raise FloatingPointError(stage.size, metrics)
        expected[index] = metrics.clone()
        for module in update.modules:
            if any(p.requires_grad and p.grad is None for p in module.parameters()):
                raise RuntimeError("An active parameter has no gradient")
    for optimizer in update.optimizers:
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    pool = torch.cuda.graph_pool_handle()
    graphs = {}
    for index in order:
        stage = data.stages[index]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream()):
            measures = update.step(buffers[index])
        graphs[index] = Capture(graph, buffers[index], measures, stage)
        graph.replay()
        torch.cuda.synchronize()
        print(
            "captured",
            stage.size.label,
            stage.size.batch,
            "peak GiB",
            torch.cuda.max_memory_allocated() / 2**30,
            flush=True,
        )
    for index in [*range(len(graphs)), *reversed(range(len(graphs)))]:
        current = graphs[index]
        current.graph.replay()
        actual = current.metrics.clone()
        if not torch.isfinite(actual).all():
            raise FloatingPointError(data.sizes[index], actual)
        torch.testing.assert_close(actual, expected[index], rtol=0.005, atol=0.0002)
    if [signature(module) for module in update.modules] != frozen:
        raise RuntimeError("Parameters changed during zero-rate warmup")
    for optimizer in update.optimizers:
        for state in optimizer.state.values():
            for value in state.values():
                value.zero_()
    return [graphs[index] for index in range(len(graphs))]
