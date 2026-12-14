"""Train an independent AR03 window transformer using only a single VAE's frozen means."""

import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from backbone import create, draw
from protocol import scales, write_json

BATCH = 16
MATCHED = 15136
GROUP = 8
DURATION = 1800


def fit(
    target: torch.Tensor, source: torch.Tensor, stats: dict, output: Path, seed: int, smoke: bool
) -> dict:
    """Train on fixed [N,C,32,32] / [N,C,16,16] FP16 CUDA maps. Only the Steppe weights change."""
    module, _, model, report = create(target.size(1), seed)
    assert source.shape == (len(target), target.size(1), 16, 16)
    mean, spread, residual = scales_for(stats, "cuda")
    assert target.size(1) == mean.size(1)
    model.train().cuda()
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=rate,
        betas=module.ADAM_BETAS,
        weight_decay=module.WEIGHT_DECAY,
        capturable=True,
        fused=True,
    )
    extra = torch.Generator(device="cuda").manual_seed(seed + 309)
    tail = torch.Generator(device="cuda").manual_seed(seed + 349) if target.size(1) > 48 else None
    device = torch.device("cuda")
    moment = time.monotonic()

    def step() -> torch.Tensor:
        """One CUDA step returning [loss, grad norm, first and last indices, first sigma and normal draws]."""
        optimizer.zero_grad(set_to_none=True)
        index = torch.randint(len(target), (BATCH,), device=device)
        high = target.index_select(0, index).float()
        low = source.index_select(0, index).float()
        clean = (high - module.align_source(low)) / residual
        normalized = (low - mean) / spread
        noise, common = draw(BATCH, high.size(1), high.size(-1), device, None, extra, tail)
        sigma = module.sample_training_sigmas(BATCH, "cuda")
        blend = sigma[:, None, None, None]
        samples = (1 - blend) * clean + blend * noise
        with torch.autocast("cuda", module.TRAINING_DTYPE, cache_enabled=False):
            velocity = model(samples, sigma, normalized)
        loss = nn.functional.mse_loss(velocity.float(), noise - clean)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), module.GRADIENT_CLIP_NORM)
        optimizer.step()
        return torch.stack(
            [
                loss.detach(),
                norm,
                index[0].float(),
                index[-1].float(),
                sigma[0],
                common[0, 0, 0, 0],
                common[-1, -1, -1, -1],
            ]
        )

    torch.cuda.manual_seed(seed + 102)
    initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
    for _ in range(5):
        step()
    graph = torch.cuda.CUDAGraph()
    if target.size(1) > 32:
        graph.register_generator_state(extra)
    if tail is not None:
        graph.register_generator_state(tail)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        diagnostics = step()
    graph.replay()
    warm = diagnostics.detach().clone()
    graph.replay()
    assert not torch.equal(warm[2:], diagnostics[2:])
    for name, value in model.state_dict().items():
        assert torch.equal(initial[name], value), name
    del initial
    for state in optimizer.state.values():
        for value in state.values():
            value.zero_()
    torch.cuda.manual_seed(seed + 102)
    extra.manual_seed(seed + 309)
    if tail is not None:
        tail.manual_seed(seed + 349)
    torch.cuda.synchronize()
    report.update(
        warmup_seconds=time.monotonic() - moment, batch=BATCH, seed=seed, points={}, summaries=[]
    )
    seconds = 0.0
    count = 0
    elapsed_at_match = None
    match = 32 if smoke else MATCHED
    duration = 0 if smoke else DURATION
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    while seconds < duration or count < match:
        warmup = min(1.0, (count + GROUP) / module.WARMUP_STEPS)
        decay = 1.0
        if elapsed_at_match is not None:
            start = max(0.5 * duration, elapsed_at_match)
            decay = min(1.0, max(0.01, (duration - seconds) / max(1.0, duration - start)))
        rate.fill_(module.LEARNING_RATE * warmup * decay)
        for _ in range(GROUP):
            graph.replay()
        count += GROUP
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        save = []
        if count == match:
            save.append("matched")
            elapsed_at_match = seconds
        if (
            seconds >= duration
            and "timed" not in report["points"]
            and (not smoke or count == match)
        ):
            save.append("timed")
        if count % 512 == 0 or save or count == GROUP:
            loss, norm, *fingerprint = diagnostics.tolist()
            assert math.isfinite(loss + norm)
            current = dict(
                seconds=seconds, steps=count, loss=loss, norm=norm, draw=fingerprint, lr=float(rate)
            )
            report["summaries"].append(current)
            print(count, round(seconds, 2), round(loss, 5), round(norm, 5), save, flush=True)
        if save:
            paused = time.monotonic()
            file = save[0] + ".pt"
            torch.save(model.state_dict(), output / file)
            for key in save:
                report["points"][key] = dict(**current, file=file)
            write_json(output / "training.json", report)
            torch.cuda.synchronize()
            started += time.monotonic() - paused
    report["training_gb"] = torch.cuda.max_memory_allocated() / 1e9
    write_json(output / "training.json", report)
    return report


def scales_for(stats: dict, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get FP32 training HR mean, SD and residual SD [1,C,1,1] with arbitrary C."""
    if len(stats["mean"]) == 32:
        return scales(stats, device)
    values = [
        torch.tensor(stats[key], device=device, dtype=torch.float32)[None, :, None, None]
        for key in ("mean", "std", "residual_std")
    ]
    assert torch.cat(values).isfinite().all() and (values[1] > 0).all() and (values[2] > 0).all()
    return values[0], values[1], values[2]
