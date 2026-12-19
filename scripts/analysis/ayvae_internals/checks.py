"""CPU checks for shifted masks, actual interventions and independent channel statistics."""

from contextlib import ExitStack
from copy import deepcopy

import numpy as np
import torch
from ablate import metrics, reference, replay
from attention import SCALARS, AttentionMonitor, entropy, output_statistics
from features import DESCRIPTORS, describe, design, measure
from grid import component, held_out_template
from interventions import ALTERNATIVES, change, replacement
from late import alternatives, outputs
from phase import MODES, replace_source

from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.scaling import config
from stdev.pipelines.flux2.model import TransformerBlock, shifted_window_mask, window_partition


def check_control(model: AyUpscaler, inputs: tuple) -> None:
    """On a two-head model compare hooks to equivalent changes in independent weight copies."""
    base, cache, _ = reference(model, inputs)
    for number in (1, 2):
        layer = number - 1
        for method in ("zero", "uniform", "identity"):
            other = deepcopy(model)
            block = other.blocks[layer]
            if method == "zero":
                block.attention_output.weight[:, 64:] = 0
            if method == "uniform":
                block.qkv.weight[64:128] = 0
                block.qkv.bias[64:128] = 0
                block.relative_bias[1] = 0
            with change(model, f"B{number:02d}.H02", method):
                edited = replay(model, cache, layer)
                torch.testing.assert_close(edited, model(*inputs), atol=0, rtol=0)
                torch.testing.assert_close(edited, other(*inputs), atol=2e-5, rtol=1e-4)
            torch.testing.assert_close(base, model(*inputs), atol=0, rtol=0)
    with change(model, "B02.H01+B02.H02"):
        joint = model(*inputs)
    with change(model, "B02.H*"):
        torch.testing.assert_close(joint, model(*inputs), atol=0, rtol=0)
    for name in ("S1", "B01.A", "B02.F", "B02.N0010", "mean/B03.H01", "uniform/B01.H*+B02.H*"):
        with change(model, name):
            value = model(*inputs)
        label = torch.randn_like(base)
        observed = metrics(value, base, label)
        assert observed[:, 5].min() > 0, name
        exact = ((value.double() - label).square() - (base.double() - label).square()).mean(
            (1, 2, 3)
        )
        torch.testing.assert_close(
            (2 * observed[:, 0] + observed[:, 1]).double() / 3, exact, atol=5e-7, rtol=5e-6
        )


def check_maps(model: AyUpscaler, inputs: tuple) -> None:
    """Verify combined mask behavior, entropy limits, duplicate head scores and silent projections."""
    base = model(*inputs)
    monitor = AttentionMonitor(model)
    with ExitStack() as context:
        monitor.attach(context)
        torch.testing.assert_close(base, model(*inputs), atol=0, rtol=0)
        data = monitor.collect()
    assert data["metrics"][..., SCALARS.index("sdpa_error")].max() < 1e-5
    np.testing.assert_allclose(np.diagonal(data["pairs"], axis1=2, axis2=3), 1, atol=2e-5)
    torch.testing.assert_close(monitor.maps.sum(-1), torch.full_like(monitor.maps.sum(-1), 2))
    expected = torch.tensor([0, np.log(64)], dtype=torch.float32)
    torch.testing.assert_close(
        entropy(torch.stack([torch.eye(64)[0], torch.ones(64) / 64])), expected
    )
    values = torch.randn(2, 16, 64, 64).repeat(1, 1, 1, 2)
    weight = torch.randn(128, 64).repeat(1, 2)
    gate = torch.randn(2, 128)
    power, similarity = output_statistics(values, weight, gate, 2)
    for gram in similarity:
        torch.testing.assert_close(gram, torch.ones_like(gram), atol=3e-6, rtol=1e-5)
    empirical = (values[..., :64] @ weight[:, :64].T) * gate[:, None, None, :]
    direct = empirical.var((1, 2), correction=0).mean(1).sqrt()
    torch.testing.assert_close(power[3][:, 0], direct)
    weight[:, 64:] = 0
    power, _ = output_statistics(values, weight, gate, 2)
    assert power[3][:, 1].max() == 0


def check_descriptors() -> None:
    """Check geometric labels and the partial correlation implementation against linear least squares."""
    rng = np.random.default_rng(33)
    pixels = rng.uniform(size=(512, 512, 3)).astype(np.float32)
    values, controls = describe(pixels)
    rotated, _ = describe(np.ascontiguousarray(np.rot90(pixels)))
    np.testing.assert_allclose(values[:, :, 6:8], -np.rot90(rotated, -1)[:, :, 6:8], atol=1e-5)
    activity = rng.normal(size=(32, 32, 4))
    matrix = design(values, controls)
    measured = measure(torch.tensor(activity[None]), torch.tensor(matrix[None]))[0].numpy()
    x = activity[1:-1, 1:-1].reshape(900, -1)
    y = values[1:-1, 1:-1].reshape(900, -1)
    c = controls[1:-1, 1:-1].reshape(900, -1)
    c = np.c_[np.ones(len(c)), c]
    joined = np.c_[x, y[:, 4:]]
    residual = joined - c @ np.linalg.lstsq(c, joined, rcond=None)[0]
    target = np.c_[np.corrcoef(np.c_[x, y].T)[:4, 4:], np.corrcoef(residual.T)[:4, 4:]]
    assert target.shape[1] == len(DESCRIPTORS) * 2 - 4
    np.testing.assert_allclose(measured, target, atol=2e-6)


def check_phases() -> None:
    """Check phase constraints and preserve the per-cell mean in synthetic source controls."""
    for shifted in (False, True):
        block = TransformerBlock(config(1), shift=shifted)
        block.relative_bias.normal_()
        projected = block.qkv(torch.randn(1, 16, 24, 128))
        inputs = window_partition(projected).unflatten(-1, (3, 2, 64))
        query, key, values = inputs[:, :, :, 0, 1], inputs[:, :, :, 1, 1], inputs[:, :, :, 2, 1]
        weights = block.query_norm(query) @ block.key_norm(key).transpose(-2, -1) / 8
        bias = block.relative_bias[1, block.relative_index]
        valid = (
            shifted_window_mask(16, 24, block.shift, projected.device)
            if shifted
            else torch.ones(6, 64, 64, dtype=torch.bool)
        )
        coords = torch.arange(64)
        same_x = coords[:, None] % 2 == coords[None, :] % 2
        same_y = (coords[:, None] // 8) % 2 == (coords[None, :] // 8) % 2
        for method in ALTERNATIVES:
            logits = torch.zeros_like(weights)
            if method in ("restrict", "content"):
                logits += weights
            if method in ("restrict", "positional"):
                logits += bias
            allowed = valid.clone()
            if method in ("same", "opposite", "restrict"):
                allowed &= (~same_x & ~same_y) if method == "opposite" else (same_x & same_y)
                torch.testing.assert_close(allowed.sum(-1) * 4, valid.sum(-1))
            manual = logits.masked_fill(~allowed, -torch.inf).softmax(-1) @ values
            result = replacement(block, projected, 64, 128, method)
            torch.testing.assert_close(manual, result.expand_as(manual), atol=1e-6, rtol=1e-5)
    features = torch.randn(2, 100, 12, 8)
    offsets = torch.randint(4, (2, 6, 4))
    for mode in MODES:
        output = replace_source(features, mode, offsets)
        torch.testing.assert_close(
            torch.nn.functional.avg_pool2d(features, 2), torch.nn.functional.avg_pool2d(output, 2)
        )
        if "permutation" in mode:
            torch.testing.assert_close(
                features.flatten(2).sort(-1).values, output.flatten(2).sort(-1).values
            )


def check_linearization() -> None:
    """Check every final-block edit on a shifted pair of heads, including boundary windows."""
    block = TransformerBlock(config(1), shift=True)
    block.relative_bias.normal_()
    projected = block.qkv(torch.randn(1, 16, 24, 128))
    result, stats = outputs(block, projected, torch.tensor([0, 1]))
    assert stats.shape == (2, 5)
    for how, reference_method in [
        ("position", "positional"),
        ("content", "content"),
        ("uniform", "uniform"),
    ]:
        torch.testing.assert_close(
            result[how][..., 1, :], replacement(block, projected, 64, 128, reference_method)
        )
    torch.testing.assert_close(result["exact"], result["uniform"] + result["deviation"])
    valid = shifted_window_mask(16, 24, block.shift, projected.device)[:, None]
    permutation = torch.arange(64) ^ 27
    torch.testing.assert_close(valid, valid.index_select(-2, permutation))
    qkv = window_partition(projected)[0].unflatten(-1, (3, 2, 64)).permute(2, 0, 3, 1, 4)
    query = block.query_norm(qkv[0])
    key = block.key_norm(qkv[1])
    bias = block.relative_bias[:, block.relative_index]
    logits = query @ key.transpose(-2, -1) / 8
    direct = torch.nn.functional.scaled_dot_product_attention(
        query, key, qkv[2], attn_mask=bias.masked_fill(~valid, -torch.inf)
    )
    torch.testing.assert_close(direct, result["exact"][0].transpose(1, 2), atol=2e-6, rtol=2e-5)
    first, _ = alternatives(logits * 0.001, bias * 0.001, qkv[2], valid)
    assert (first["linear"] - first["exact"]).abs().max() < 2e-5
    flat, _ = alternatives(logits * 0, bias * 0, qkv[2], valid)
    for how in ("uniform", "position", "content", "linear", "swap", "shuffle"):
        torch.testing.assert_close(flat["exact"], flat[how], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(flat["deviation"], flat["zero"], atol=1e-6, rtol=1e-6)


def check_repeating_errors() -> None:
    """Compare the folded grid computation against held-out pixel subtraction at both offsets."""
    rng = np.random.default_rng(5819)
    inputs = rng.normal(size=(6, 3, 64, 64, 3))
    stripes = rng.normal(size=(3, 8, 8, 3))
    inputs += np.tile(stripes, (1, 8, 8, 1))[None]
    folded = inputs.reshape(6, 3, 4, 16, 4, 16, 3).mean((2, 4))
    signal = component(folded, 8)
    reconstructed = sum(
        np.tile(component(folded, side), (1, 1, 16 // side, 16 // side, 1))
        for side in (2, 4, 8, 16)
    )
    np.testing.assert_allclose(
        reconstructed, folded - folded.mean((2, 3), keepdims=True), atol=1e-12
    )
    pixels = inputs.reshape(6, 3, 8, 8, 8, 8, 3).mean((2, 4))
    coarse = inputs.reshape(6, 3, 16, 4, 16, 4, 3).mean((2, 4))
    detailed = pixels - np.tile(coarse, (1, 1, 2, 2, 1))
    np.testing.assert_allclose(signal, detailed, atol=1e-12)
    mse = (inputs**2).mean((2, 3, 4))
    rows = [{} for _ in range(3)]
    held_out_template(signal, mse, rows)
    for label, offset in (("aligned", 0), ("shifted", 4)):
        trial = []
        for i, frame in enumerate(inputs):
            pattern = np.delete(detailed, i, axis=0).mean(0)
            error = frame - np.tile(np.roll(pattern, offset, axis=1), (1, 8, 8, 1))
            trial.append((error**2).mean((1, 2, 3)))
        gain = 10 * np.log10(mse / np.array(trial))
        np.testing.assert_allclose([r[label + "_gain_db"] for r in rows], gain.mean(0), atol=1e-12)
        np.testing.assert_array_equal([r[label + "_improved"] for r in rows], (gain > 0).sum(0))


def check_offsets() -> None:
    """Verify the per-offset factorization, dilated pooling and clipped window rules by enumeration."""
    from offsets import decompose, local_pool, mix, response

    from stdev.pipelines.flux2.model import window_merge

    height, width = 16, 24
    image = torch.randn(1, height, width, 4)
    average = torch.rand(64, 64).softmax(-1)
    values = window_partition(image)
    mean, phase, cell, interaction = decompose(values)
    parts = (mean, phase, cell, interaction)
    torch.testing.assert_close(sum(parts).reshape_as(values), values)
    torch.testing.assert_close(sum(x.square().mean() for x in parts), values.square().mean())
    for method, expected in [
        ("mean", mean),
        ("mean_phase", mean + phase),
        ("mean_cell", mean + cell),
        ("additive", mean + phase + cell),
        ("drop_phase", mean + cell + interaction),
        ("drop_cell", mean + phase + interaction),
        ("fixed_phase", mean + phase),
        ("replace_phase", mean + phase + cell + interaction),
    ]:
        direct = response(values, method, phase.reshape(2, 2, -1))
        torch.testing.assert_close(direct, expected.expand_as(interaction).reshape_as(values))
    for side in (3, 5):
        for spacing in (1, 2):
            pad = spacing * (side // 2)
            ones = torch.ones((4, 1, side, side))
            params = dict(groups=4, padding=pad, dilation=spacing)
            numerator = torch.nn.functional.conv2d(image.permute(0, 3, 1, 2), ones, **params)
            count = torch.nn.functional.conv2d(
                torch.ones_like(image).permute(0, 3, 1, 2), ones, **params
            )
            target = (numerator / count).permute(0, 2, 3, 1)
            torch.testing.assert_close(local_pool(image, side, spacing), target)
            for shift in (0, 4):
                moved = image.roll((-shift, -shift), (1, 2))
                output = mix(
                    moved, ("box" if spacing == 1 else "spaced") + str(side), shift, average
                )
                torch.testing.assert_close(
                    window_merge(output, height, width).roll((shift, shift), (1, 2)), target
                )
    for shift in (0, 4):
        moved = image.roll((-shift, -shift), (1, 2))
        valid = (
            shifted_window_mask(height, width, shift, image.device)
            if shift
            else torch.ones(6, 64, 64, dtype=torch.bool)
        )
        key = torch.arange(64)
        match = (key % 2 == key[:, None] % 2) & ((key // 8) % 2 == (key[:, None] // 8) % 2)
        other = match & ~torch.eye(64, dtype=torch.bool)
        nearby = (key % 8 // 2 == key[:, None] % 8 // 2) & (key // 16 == key[:, None] // 16)
        for rule, kernel in [
            ("empirical", average),
            ("empirical_same", average * match),
            ("other_cells", other),
            ("self", torch.eye(64)),
            ("siblings", nearby),
        ]:
            p = (kernel * valid).float()
            expected = p @ window_partition(moved) / p.sum(-1, keepdim=True)
            torch.testing.assert_close(mix(moved, rule, shift, average), expected)


def check_contrasts() -> None:
    """Verify cell-level signed contrasts against explicit 2×2 patterns and both window layouts."""
    from offsets import CONTRASTS, change_contrast, contrasts

    from stdev.pipelines.flux2.model import window_merge

    pixels = torch.randn(2, 16, 24, 5)
    patterns = torch.tensor(
        [
            [[1, 1], [1, 1]],
            [[1, 1], [-1, -1]],
            [[1, -1], [1, -1]],
            [[1, -1], [-1, 1]],
        ]
    ).float()
    cells = pixels.reshape(2, 8, 2, 12, 2, 5)
    for shift in (0, 4):
        windows = window_partition(pixels.roll((-shift, -shift), (1, 2)))
        terms = contrasts(windows)
        torch.testing.assert_close(sum(terms).reshape_as(windows), windows)
        torch.testing.assert_close(sum(x.square().mean() for x in terms), windows.square().mean())
        for name, raw in zip(CONTRASTS[1:], patterns[1:], strict=True):
            signs = raw[None, None, :, None, :, None]
            mode = (cells * signs).mean((2, 4), keepdim=True) * signs
            for action, expected in [
                ("keep", cells.mean((2, 4), keepdim=True) + mode),
                ("drop", cells - mode),
            ]:
                result = change_contrast(windows, f"{action}_{name}")
                actual = window_merge(result, 16, 24).roll((shift, shift), (1, 2))
                torch.testing.assert_close(actual, expected.reshape_as(pixels))


def run() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(129)
    model = AyUpscaler(config(1)).eval()
    for block in model.blocks:
        block.relative_bias.normal_(std=0.5)
        block.modulation[-1].weight.normal_(std=0.02)
    model.output.weight.normal_(std=0.04)
    for source_block in model.source_encoder.blocks:
        source_block.conv_second.weight.normal_(std=0.01)
    inputs = (
        torch.randn(2, 48, 64, 96),
        torch.tensor([0.25, 0.75]),
        torch.randn(2, 48, 32, 48),
        torch.tensor([0.09, 0.2]),
        torch.tensor([True, False]),
    )
    check_control(model, inputs)
    check_maps(model, inputs)
    check_descriptors()
    check_phases()
    check_linearization()
    check_repeating_errors()
    check_offsets()
    check_contrasts()
    print(
        "Passed residual replay, head ablation, shifted masks, attention metrics, texture and grid controls"
    )
