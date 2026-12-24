"""Validate the successive eliminations against exact constrained fits and exercise the decoders."""

import sys
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from stdev.paths import REPOSITORY_ROOT
from stdev.pipelines.taiga.channels import layers, penalty, second_moment, select
from stdev.pipelines.taiga.direct import SPACES

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
from initialize import construct
from narrow import fit


def equations() -> None:
    """Solve the constrained problem independently after each removal."""
    initial = 8
    layer = nn.Conv2d(initial, 11, 3, padding=1)
    values = torch.randn(12, initial, 16, 16)
    values[:, 1] = values[:, 4] * 0.85 + 0.15 * values[:, 6]
    moment = second_moment(values)
    matrix = penalty(moment, 1e-5)
    starting = torch.cat(
        [layer.weight.detach().flatten(1), layer.bias.detach()[:, None]], 1
    ).T.double()
    available = set(range(initial))
    solutions = select(layer, moment, range(1, initial))
    previous = 0.0
    for k in reversed(range(1, initial)):
        losses = {}
        for remove in available:
            channels = sorted(available - {remove})
            keep = torch.tensor([9 * c + j for c in channels for j in range(9)] + [len(matrix) - 1])
            submatrix = matrix[keep][:, keep]
            answer = torch.zeros_like(starting)
            answer[keep] = torch.linalg.solve(submatrix, matrix[keep] @ starting)
            difference = answer - starting
            loss = (difference * (matrix @ difference)).sum().item()
            losses[remove] = (loss, answer[keep])
        best = min(losses, key=lambda key: losses[key][0])
        available.remove(best)
        reference, answer = losses[best]
        current = solutions[k]
        assert current.channels.tolist() == sorted(available)
        assert previous <= current.error and abs(current.error - reference) < 1e-8
        previous = current.error
        fitted = torch.cat([current.weight.flatten(1), current.bias[:, None]], 1).T
        torch.testing.assert_close(fitted, answer.float(), atol=1e-6, rtol=1e-6)
    print("All seven constrained solutions and their deletion decisions agree")


def check(source: str, network: dict, stage: str) -> None:
    """Ensure the compact training model has the expected gradients and tile alignment."""
    space = SPACES[source]
    info = dict(space=asdict(space), effort="low", network=network, fit={})
    parent = construct(info)
    cells = 256 // space.stride
    means = np.random.default_rng(7215).standard_normal(
        (24, space.channels, cells + 4, cells + 6), dtype=np.float32
    )
    candidates = fit(parent, info, means, stage, [8, 16], count=16, check=8)
    for channels, (student, meta) in candidates.items():
        tensor = torch.from_numpy(means[16:18])
        predicted = student(tensor)
        predicted.abs().mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters()
        )
        assert meta["network"][stage] == channels
        if stage == "branch":
            retained = meta["fit"]["pruning"]["kept"]
            assert len(retained) == len(student.coarse) == network["depth"]
            for index, channel_ids in enumerate(retained):
                block = student.coarse[index].branch
                assert block[0].out_channels == block[2].in_channels == channels
                assert block[0].in_channels == block[2].out_channels == network["width"]
                torch.testing.assert_close(
                    block[0].weight, parent.coarse[index].branch[0].weight[channel_ids]
                )
        before, after = layers(student, stage)
        assert student.get_submodule(after).in_channels == channels
        assert student.get_submodule(before).out_channels % channels == 0
        with torch.no_grad():
            torch.testing.assert_close(
                student.decode(tensor, core=128), predicted * 0.5 + 0.5, atol=5e-6, rtol=5e-6
            )
        print(source, stage, channels, after, "RMS", round(meta["fit"]["pruning"]["rms_levels"], 6))


def main() -> None:
    torch.manual_seed(8081)
    equations()
    for source in SPACES:
        network = dict(kind="preview", width=32, depth=0, middle=24, fine=24, skip_trunk=True)
        check(source, network | dict(packed=True), "width")
        check(source, network | dict(direct=True), "width")
        check(source, network | dict(direct=True), "middle")
        check(source, network, "middle")
        check(source, network, "fine")
        check(source, network | dict(depth=2, packed=True), "branch")
        check(source, network | dict(depth=3, direct=True, skip_trunk=False), "branch")


if __name__ == "__main__":
    main()
