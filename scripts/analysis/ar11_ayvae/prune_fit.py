"""Fit a one-call Steppe student after structured pruning, using only training examples."""

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import ModuleType

import torch
from safetensors.torch import load_file
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fold import convert
from velocity import images

PHASE = "ar11_ayvae"
OUTPUTS = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "pruning"


def condition_alignment(model: nn.Module, teacher: nn.Module, indices: list[int]) -> None:
    """Match the gates and scale offsets before the first one-call update."""
    full = teacher.conditioning(torch.ones(1))
    local = model.conditioning(torch.ones(1))
    for j in range(len(indices) + 1):
        if j == len(indices):
            left = teacher.output_modulation
            right = model.output_modulation
            groups = 2
        else:
            left = teacher.blocks[indices[j]].modulation
            right = model.blocks[j].modulation
            groups = 6
        desired = left(full).view(groups, -1)[:, : model.output.in_features].reshape(-1)
        right[1].bias.add_(desired - right(local)[0])
        torch.testing.assert_close(desired, right(local)[0], atol=2e-6, rtol=1e-5)


def selected_blocks(kind: str, count: int) -> list[int]:
    """Keep blocks in pairs or remove one contiguous even-length gap."""
    gap = 12 - count
    if kind == "front":
        return list(range(count))
    if kind == "back":
        return list(range(gap, 12))
    if kind == "edges":
        return list(range(count // 2)) + list(range(count // 2 + gap, 12))
    if kind == "spaced":
        pairs = torch.linspace(0, 5, count // 2).round().int().tolist()
        return [2 * i + j for i in pairs for j in (0, 1)]
    raise ValueError(kind)


def prune(module: ModuleType, teacher: nn.Module, effort: int, kind: str, align: bool) -> nn.Module:
    """Use the original structured width cut on a chosen set of alternating teacher blocks."""
    model = module.network_at(effort)
    indices = selected_blocks(kind, len(model.blocks))
    assert all(i % 2 == j % 2 for i, j in enumerate(indices))
    full = teacher.state_dict()
    for name, p in model.named_parameters():
        key = name
        if key.startswith("blocks."):
            _, block, tail = key.split(".", 2)
            key = f"blocks.{indices[int(block)]}.{tail}"
        p.copy_(module.project(key, full[key], p.shape))
    if align:
        condition_alignment(model, teacher, indices)
    return model.eval().requires_grad_(False)


def forward(
    model: nn.Module, source: torch.Tensor, base: torch.Tensor, noise: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized source [N,32,h,h], base and noise [N,32,2h,2h] to [N,2h,2h,32] velocity and [N,2h,2h,D] features."""
    readouts = []

    def record(module: nn.Module, inputs: tuple[torch.Tensor, ...], result: torch.Tensor) -> None:
        """Save the pre-output [B,H,W,D] token field of each [B,H,W,32] prediction."""
        readouts.append(inputs[0])

    handle = model.output.register_forward_hook(record)
    try:
        values = []
        for x, b, z in zip(source.split(4), base.split(4), noise.split(4), strict=True):
            encoded = model.source_encoder(x)
            values.append(model.velocity(z, torch.ones(len(z)), encoded, b).permute(0, 2, 3, 1))
        return torch.cat(values), torch.cat(readouts)
    finally:
        handle.remove()


def fit(features: torch.Tensor, target: torch.Tensor, split: int) -> torch.Tensor:
    """Regress the last layer on [N,H,W,D] tokens and [N,H,W,32] velocity, returning all [N,H,W,32] predictions."""
    design = features.flatten(0, 2).double()
    design = torch.cat((design, torch.ones(len(design), 1)), dim=-1)
    n = split * features.shape[1] * features.shape[2]
    gram = design[:n].T @ design[:n]
    gram.diagonal().add_(1e-4 * gram.diagonal().mean())
    rhs = design[:n].T @ target[:split].reshape(n, -1).double()
    solution = torch.linalg.solve(gram, rhs)
    return (design @ solution).float().view_as(target)


def error(pred: torch.Tensor, truth: torch.Tensor) -> float:
    """MSE for paired [N,H,W,32] predictions and labels."""
    return float((pred - truth).square().mean())


def basis(teacher: nn.Module, width: int) -> torch.Tensor:
    """Build orthonormal [width,full_width] rows that preserve the all-ones direction."""
    full = teacher.output.in_features
    if width == full:
        return torch.eye(full)
    weights = [
        teacher.input_conv.weight.flatten(1),
        teacher.source_encoder.output.weight.flatten(1),
        teacher.output.weight.T,
    ]
    covariance = torch.zeros(full, full, dtype=torch.float64)
    for weight in weights:
        w = weight.double()
        w -= w.mean(0)
        covariance.add_(w @ w.T / torch.square(w).sum())
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    if eigenvalues[-width + 1] <= 0 or eigenvalues[0].abs() > 1e-8:
        raise ValueError("Degenerate basis")
    compact = torch.eye(width, dtype=torch.float64)
    compact[:, 0].fill_(1)
    centered = torch.linalg.qr(compact).Q[:, 1:]
    matrix = centered @ eigenvectors[:, -width + 1 :].T + 1 / math.sqrt(full * width)
    torch.testing.assert_close(
        matrix @ matrix.T, torch.eye(width, dtype=torch.float64), atol=1e-8, rtol=1e-8
    )
    torch.testing.assert_close(
        matrix.sum(1),
        torch.full((width,), math.sqrt(full / width), dtype=torch.float64),
        atol=1e-8,
        rtol=1e-8,
    )
    return matrix.float()


def initialize_modulation(block: nn.Module, width: int) -> None:
    """The projected block contains its own shifts and gates, so initialize the new time affine to identity."""
    block.modulation[1].weight.zero_()
    bias = block.modulation[1].bias.view(6, width)
    bias.zero_()
    bias[2::3].fill_(1)


def indices(weight: torch.Tensor, count: int, group: int, ranked: bool) -> torch.Tensor:
    """Choose groups of [hidden] inputs in [projected_width,hidden] by output energy."""
    if not ranked:
        return torch.arange(count)
    norms = weight.square().sum(0).unflatten(0, (-1, group)).sum(1)
    choices = norms.topk(count // group).indices.sort().values
    return (group * choices[:, None] + torch.arange(group)).flatten()


def rewrite_block(
    full: nn.Module, small: nn.Module, projection: torch.Tensor, gain: float, ranked: bool
) -> None:
    """Compress one folded attention and MLP block with [small,large] residual projection."""
    width = projection.shape[0]
    initialize_modulation(small, width)
    for output, hidden, group in (
        ("attention_output", width, 64),
        ("feed_forward_output", width * 4, 1),
    ):
        big_out = getattr(full, output)
        little_out = getattr(small, output)
        projected = projection @ big_out.weight
        selection = indices(projected, hidden, group, ranked)
        little_out.weight.copy_(projected[:, selection])
        little_out.bias.copy_(projection @ big_out.bias)
        if group == 64:
            small.relative_bias.copy_(full.relative_bias[selection[::64] // 64])
            rows = (selection[None, :] + projection.shape[1] * torch.arange(3)[:, None]).flatten()
            small.qkv.weight.copy_((full.qkv.weight[rows] @ projection.T) * gain)
            small.qkv.bias.copy_(full.qkv.bias[rows])
        else:
            small.feed_forward_input.weight.copy_(
                (full.feed_forward_input.weight[selection] @ projection.T) * gain
            )
            small.feed_forward_input.bias.copy_(full.feed_forward_input.bias[selection])
            small.feed_forward_conv.weight.copy_(full.feed_forward_conv.weight[selection])
            small.feed_forward_conv.bias.copy_(full.feed_forward_conv.bias[selection])


def project_model(
    teacher: nn.Module,
    pruned: nn.Module,
    kind: str,
    gain: float,
    ranked: bool,
) -> tuple[nn.Module, torch.Tensor]:
    """Take a pruned student and rotate the residual stream to [small,large] orthonormal coordinates."""
    student = copy.deepcopy(pruned)
    matrix = basis(teacher, student.output.in_features)
    student.input_conv.weight.copy_(
        (matrix @ teacher.input_conv.weight.flatten(1)).reshape_as(student.input_conv.weight)
    )
    student.input_conv.bias.copy_(matrix @ teacher.input_conv.bias)
    source = student.source_encoder.output
    target = teacher.source_encoder.output
    source.weight.copy_(
        (matrix @ target.weight.flatten(1)[:, : source.in_channels])[:, :, None, None]
    )
    source.bias.copy_(matrix @ target.bias)
    for block, position in zip(
        student.blocks, selected_blocks(kind, len(student.blocks)), strict=True
    ):
        rewrite_block(teacher.blocks[position].core, block, matrix, gain, ranked)
    student.output_modulation[1].weight.zero_()
    student.output_modulation[1].bias.zero_()
    student.output.weight.copy_((teacher.output.weight @ matrix.T) * gain)
    student.output.bias.copy_(teacher.output.bias)
    return student, matrix


def fit_source(
    teacher: nn.Module, student: nn.Module, source: torch.Tensor, matrix: torch.Tensor
) -> None:
    """Fit the last source convolution with normalized [N,32,h,h] inputs and a [small,large] projection."""
    design = []

    def record(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        """Save [N,C,H,W] features before the 1x1 source convolution."""
        design.append(args[0].movedim(1, -1).flatten(0, 2))

    handle = student.source_encoder.output.register_forward_pre_hook(record)
    try:
        labels = []
        for x in source.split(4):
            student.source_encoder(x)
            labels.append(teacher.source_encoder(x).movedim(1, -1).flatten(0, 2) @ matrix.T)
    finally:
        handle.remove()
    x = torch.cat(design).double()
    x = torch.cat((x, torch.ones(len(x), 1)), dim=-1)
    gram = x.T @ x
    gram.diagonal().add_(1e-4 * gram.diagonal().mean())
    solution = torch.linalg.solve(gram, x.T @ torch.cat(labels).double())
    student.source_encoder.output.weight.copy_(solution[:-1].T[:, :, None, None])
    student.source_encoder.output.bias.copy_(solution[-1])


def solve(
    layer: nn.Linear, features: torch.Tensor, target: torch.Tensor, ridge: float
) -> torch.Tensor:
    """Replace a linear layer with a ridge fit from [B,H,W,C] features to [B,H,W,D] targets and return fitted predictions."""
    assert features.shape[:-1] == target.shape[:-1]
    x = features.reshape(-1, features.shape[-1]).double()
    x = torch.cat((x, torch.ones(len(x), 1, device=x.device)), dim=-1)
    y = target.reshape(len(x), -1).double()
    gram = x.T @ x
    gram.diagonal().add_(ridge * gram.diagonal().mean())
    result = torch.linalg.solve(gram, x.T @ y)
    layer.weight.copy_(result[:-1].T)
    layer.bias.copy_(result[-1])
    return layer(features)


def input_tokens(
    model: nn.Module, source: torch.Tensor, base: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Source [N,32,h,h], base and noise [N,32,2h,2h] to [N,2h,2h,D] initial state."""
    features = model.source_encoder(source)
    return (model.input_conv(torch.cat((noise, base), 1)) + features).movedim(1, -1)


def attention_values(module: ModuleType, layer: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Attention features before the output linear, restored to [N,H,W,D] for regression against the teacher."""
    states = []

    def record(linear: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        """Save the unprojected attention inputs [B,windows,64,D]."""
        states.append(args[0])

    handle = layer.attention_output.register_forward_pre_hook(record)
    try:
        actual = layer._attention(tokens)
    finally:
        handle.remove()
    output = module.window_merge(states[0], tokens.shape[1], tokens.shape[2])
    if layer.shift:
        output = output.roll((layer.shift, layer.shift), (1, 2))
    torch.testing.assert_close(layer.attention_output(output), actual, atol=2e-5, rtol=2e-5)
    return output


def align(
    module: ModuleType,
    teacher: nn.Module,
    student: nn.Module,
    projection: torch.Tensor,
    kind: str,
    source: torch.Tensor,
    base: torch.Tensor,
    noise: torch.Tensor,
    ridge: float,
    inputs: bool,
) -> list[float]:
    """Fit successive projected states on [B,32,h,h] source crops, [B,32,2h,2h] base and noise, and [small,full] basis."""
    width = projection.shape[0]
    fit_source(teacher, student, source, projection)
    x = input_tokens(teacher, source, base, noise)
    y = input_tokens(student, source, base, noise)
    deviations = [error(y, x @ projection.T)]
    stages = selected_blocks(kind, len(student.blocks)) + [len(teacher.blocks)]
    assert stages[0] == 0
    for i, small in enumerate(student.blocks):
        upper = teacher.blocks[stages[i]].core
        a, b = upper.norm(x), small.norm(y)
        if inputs:
            selected = indices(projection @ upper.attention_output.weight, width, 64, True)
            rows = (selected[None, :] + projection.shape[1] * torch.arange(3)[:, None]).flatten()
            solve(small.qkv, b, upper.qkv(a)[..., rows], ridge)
        x = x + upper._attention(a)
        h = attention_values(module, small, b)
        y = y + solve(small.attention_output, h, x @ projection.T - y, ridge)
        deviations.append(error(y, x @ projection.T))
        a, b = upper.norm(x), small.norm(y)
        if inputs:
            selected = indices(projection @ upper.feed_forward_output.weight, width * 4, 1, True)
            solve(small.feed_forward_input, b, upper.feed_forward_input(a)[..., selected], ridge)
        x = x + upper._feed_forward(a)
        for omitted in range(stages[i] + 1, stages[i + 1]):
            x = teacher.blocks[omitted](x)
        h = small.feed_forward_conv(small.feed_forward_input(b).movedim(-1, 1)).movedim(1, -1)
        h = nn.functional.gelu(h, approximate="tanh")
        y = y + solve(small.feed_forward_output, h, x @ projection.T - y, ridge)
        deviations.append(error(y, x @ projection.T))
    solve(student.output, student.output_norm(y), teacher.output(teacher.output_norm(x)), ridge)
    return deviations


def compare_readouts(
    features: torch.Tensor,
    teacher: torch.Tensor,
    noise: torch.Tensor,
    count: int,
    validation: int,
) -> dict[str, float]:
    """Fit [N,H,W,D] tokens to [N,H,W,32] velocity or noise minus velocity on the first count crops."""
    endpoint = noise.movedim(1, -1) - teacher
    index = slice(-validation, None)
    return dict(
        velocity=error(fit(features, teacher, count)[index], teacher[index]),
        endpoint=error(fit(features, endpoint, count)[index], endpoint[index]),
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="0028", choices=("0028", "0029"))
    parser.add_argument("--effort", type=int, choices=(20, 5, 100), default=5)
    parser.add_argument("--side", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--fit", type=int, nargs="+", default=[16, 128])
    parser.add_argument("--validation", type=int, default=32)
    parser.add_argument("--seed", type=int, default=727)
    parser.add_argument("--ridge", type=float, default=0.01)
    args = parser.parse_args()
    if args.validation < 1 or min(args.fit) < 1 or args.ridge <= 0:
        parser.error("Use positive fit sizes, holdout count and ridge")
    start = time.monotonic()
    run = load_run(RESEARCH_DIRECTORY / PHASE / "runs/run_0053.py")
    module = sys.modules[run.get_name()]
    path = (
        RESEARCH_OUTPUTS_DIRECTORY
        / PHASE
        / f"run_{args.parent}"
        / "checkpoints/minute_05.safetensors"
    )
    teacher = module.extract(100, load_file(path)).eval().requires_grad_(False)
    source, base, _ = images(max(args.fit) + args.validation, args.side, args.seed)
    noise = torch.randn(base.shape, generator=torch.Generator().manual_seed(args.seed + 1))
    reference, _ = forward(teacher, source, base, noise)
    val = slice(-args.validation, None)
    report = dict(
        settings=vars(args),
        records={},
        teacher_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        zero=float(reference[val].square().mean()),
        teacher_seconds=time.monotonic() - start,
    )
    folded = convert(copy.deepcopy(teacher), "affine")
    if args.effort == 100:
        above, _ = project_model(folded, teacher, "front", 1.0, True)
        restored, _ = forward(above, source, base, noise)
        torch.testing.assert_close(restored, reference, atol=8e-5, rtol=5e-5)
        print("identity verified", error(restored, reference))
        return
    for name in ("front", "spaced", "aligned", "projected"):
        layout = "front" if name == "front" else "spaced"
        measured = prune(module, teacher, args.effort, layout, name == "aligned")
        if name == "projected":
            measured, _ = project_model(folded, measured, layout, 1.0, True)
        velocity, features = forward(measured, source, base, noise)
        row = dict(raw=error(velocity[val], reference[val]))
        for count in args.fit:
            row[str(count)] = compare_readouts(features, reference, noise, count, args.validation)
        report["records"][name] = row
        print(args.parent, args.effort, name, row, flush=True)
    for count in args.fit:
        timestamp = time.monotonic()
        model = prune(module, teacher, args.effort, "spaced", False)
        student, matrix = project_model(folded, model, "spaced", 1.0, True)
        deviations = align(
            module,
            folded,
            student,
            matrix,
            "spaced",
            source[:count],
            base[:count],
            noise[:count],
            args.ridge,
            True,
        )
        seconds = time.monotonic() - timestamp
        restored, features = forward(student, source, base, noise)
        adapted = compare_readouts(features, reference, noise, count, args.validation)
        row = dict(
            train=error(restored[:count], reference[:count]),
            val=error(restored[val], reference[val]),
            seconds=seconds,
            refit=adapted,
        )
        print(args.parent, args.effort, "layers", count, row, flush=True)
        report["records"][f"layers_{count}"] = dict(**row, deviations=deviations)
    report["seconds"] = time.monotonic() - start
    OUTPUTS.mkdir(exist_ok=True, parents=True)
    suffix = "_".join(map(str, (*args.fit, args.validation, args.ridge)))
    path = OUTPUTS / f"study_{args.parent}_{args.effort}_{args.side}_{args.seed}_{suffix}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(path.name, "seconds", report["seconds"])


if __name__ == "__main__":
    main()
