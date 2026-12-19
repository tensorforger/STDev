"""Per-image uncertainty, simultaneous head comparisons and compact data for the atlas."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_internals"
PRIMARY = ROOT / "h20_ema"
RESAMPLES = 10000
SEED = 413224


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )


def save_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: f"{value:.9g}" if isinstance(value, (float, np.floating)) else value
                    for k, value in row.items()
                }
            )


def boot(count: int, strata: np.ndarray | None = None) -> np.ndarray:
    """Resample whole images, retaining the number of examples from each source."""
    strata = np.zeros(count) if strata is None else np.asarray(strata)
    assert len(strata) == count
    generator = np.random.default_rng(SEED)
    weights = np.zeros((RESAMPLES, count))
    for group in np.unique(strata):
        indices = np.flatnonzero(strata == group)
        weights[:, indices] = generator.multinomial(
            len(indices), np.full(len(indices), 1 / len(indices)), size=RESAMPLES
        )
    return weights / count


def limits(data: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.quantile(weights @ data, [0.025, 0.975], axis=0))


def holm(probabilities: np.ndarray) -> np.ndarray:
    order = np.argsort(probabilities)
    corrected = np.maximum.accumulate(probabilities[order] * np.arange(len(order), 0, -1))
    return np.minimum(corrected[np.argsort(order)], 1)


def mean_interval(values: np.ndarray, weights: np.ndarray) -> dict:
    low, high = limits(values, weights)
    return dict(mean=values.mean(0), low=low, high=high)


def batches(directory: Path, skip: tuple[str, ...] = ()) -> dict:
    paths = sorted(directory.glob("batch_*.npz"))
    assert paths, directory
    fixed = ("names", "columns")
    parts = []
    for path in paths:
        with np.load(path) as data:
            parts.append({k: data[k] for k in data.files if k not in skip})
    values = {}
    for key in parts[0]:
        if key in fixed:
            values[key] = parts[0][key]
            assert all(np.array_equal(values[key], part[key]) for part in parts)
        else:
            values[key] = np.concatenate([part[key] for part in parts])
    identifiers = values.get("rows", values.get("indices"))
    assert len(identifiers) == len(set(identifiers))
    return values


def score_trials(data: dict, family: np.ndarray | None = None) -> tuple[dict, list[dict]]:
    """Score image-level deltas. Opposite-time draws from the same image stay together."""
    sources = data["sources"]
    n = len(sources)
    weights = boot(n, sources)

    def paired(value: np.ndarray) -> np.ndarray:
        return value.reshape(n, -1, *value.shape[1:]).mean(1, dtype=np.float64)

    names = data["names"]
    references = paired(data["references"])
    intact = references[:, 0].mean(1)
    scores = data["results"].astype(np.float64)
    delta = paired(scores[..., :2] @ np.array([2 / 3, 1 / 3]))
    change = paired(scores[..., 2:4] @ np.array([2 / 3, 1 / 3]))
    center = paired(scores[..., 4])
    rgb = paired(scores[..., 0])
    alpha = paired(scores[..., 1])
    confidence = weights @ delta
    averages = delta.mean(0)
    low, high = np.quantile(confidence, [0.025, 0.975], axis=0)
    if intact.min() <= 0:
        raise ValueError("Invalid reference loss")
    relative = confidence / (weights @ intact)[:, None] * 100
    percent_low, percent_high = np.quantile(relative, [0.025, 0.975], axis=0)
    wins = (delta > 0).sum(0)
    ties = (delta == 0).sum(0)
    p = binom.sf(wins - 1, n - ties, 0.5)
    if family is None:
        family = np.ones(len(names), dtype=bool)
    adjusted = np.ones(len(names))
    adjusted[family] = holm(p[family])
    se = confidence.std(0, ddof=1)
    standardized = (confidence - averages) / np.maximum(se, 1e-15)
    critical = np.quantile(np.max(np.abs(standardized[:, family]), axis=1), 0.95)
    groups = {}
    families = [family]
    for group_name, mask in (
        ("block", np.array(["." not in name for name in names])),
        ("branch", np.array([name.endswith((".A", ".F")) for name in names])),
    ):
        if not mask.any() or np.any(mask & family):
            continue
        families.append(mask)
        threshold = np.quantile(np.max(np.abs(standardized[:, mask]), axis=1), 0.95)
        for j in np.flatnonzero(mask):
            groups[j] = (threshold, group_name)
    sizes = data.get("sizes")
    tokens = np.prod(sizes, axis=1) / 64 if sizes is not None else np.full(n, 1024)
    token_mean = np.average(delta, axis=0, weights=tokens)
    token_scores = (weights @ (delta * tokens[:, None])) / (weights @ tokens)[:, None]
    token_low, token_high = np.quantile(token_scores, [0.025, 0.975], axis=0)
    token_se = token_scores.std(0, ddof=1)
    standardized_tokens = (token_scores - token_mean) / np.maximum(token_se, 1e-15)
    token_radius = np.zeros(len(names))
    for comparison in families:
        if comparison.any():
            q = np.quantile(np.max(np.abs(standardized_tokens[:, comparison]), axis=1), 0.95)
            token_radius[comparison] = q * token_se[comparison]
    metadata = dict(
        samples=n,
        draws=len(data["sigma"]),
        variants={v: int((data["variants"] == v).sum()) for v in np.unique(data["variants"])},
        hff_active=data["mask"].sum(),
        sources={s: int((sources == s).sum()) for s in np.unique(sources)},
        distinct_shapes=len(np.unique(sizes, axis=0)) if sizes is not None else 1,
        tokens=tokens.sum(),
        baseline=mean_interval(intact, weights),
        linear=references[:, 1].mean(),
        intact_rgb=references[:, 0, :32].mean(),
        intact_alpha=references[:, 0, 32:].mean(),
        token_baseline=np.average(intact, weights=tokens),
        simultaneous_threshold=critical,
        family_size=int(family.sum()),
    )
    rows = []
    for j, name in enumerate(names):
        row = dict(
            name=str(name),
            delta=averages[j],
            low=low[j],
            high=high[j],
            percent=100 * averages[j] / intact.mean(),
            percent_low=percent_low[j],
            percent_high=percent_high[j],
            win_rate=wins[j] / n,
            median=np.median(delta[:, j]),
            leave_one_low=(averages[j] * n - delta[:, j].max()) / max(1, n - 1),
            leave_one_high=(averages[j] * n - delta[:, j].min()) / max(1, n - 1),
            token_delta=token_mean[j],
            token_low=token_low[j],
            token_high=token_high[j],
            token_sim_low=token_mean[j] - token_radius[j],
            token_sim_high=token_mean[j] + token_radius[j],
            rgb_delta=rgb[:, j].mean(),
            alpha_delta=alpha[:, j].mean(),
            center_delta=center[:, j].mean(),
            change_rms=np.sqrt(change[:, j].mean()),
            min_change_rms=np.sqrt(change[:, j].min()),
            rgb_rms=np.sqrt(scores[:, j, 2].mean()),
            alpha_rms=np.sqrt(scores[:, j, 3].mean()),
        )
        if family[j]:
            row.update(
                sim_low=averages[j] - critical * se[j],
                sim_high=averages[j] + critical * se[j],
                sign_holm=adjusted[j],
            )
        if j in groups:
            threshold, _ = groups[j]
            row.update(
                sim_low=averages[j] - threshold * se[j], sim_high=averages[j] + threshold * se[j]
            )
        for source in np.unique(sources):
            chosen = sources == source
            row[source + "_delta"] = delta[chosen, j].mean()
        for label, chosen in [
            ("low_sigma", data["sigma"] < 0.5),
            ("high_sigma", data["sigma"] >= 0.5),
            ("hff", data["mask"]),
            ("null", ~data["mask"]),
        ]:
            if chosen.any():
                row[label + "_delta"] = np.mean(scores[chosen, j, :2] @ np.array([2 / 3, 1 / 3]))
        rows.append(row)
    return metadata, rows


def ablations(data: dict) -> tuple[dict, dict, list[dict]]:
    family = np.array([".H" in name for name in data["names"]])
    metadata, values = score_trials(data, family)
    heads = {r["name"]: r for r in values if ".H" in r["name"]}
    all_rows = {r["name"]: r for r in values}
    blocks = []
    for row in values:
        if "." in row["name"]:
            continue
        row["relative_update"] = data["ratios"][:, len(blocks)].mean(dtype=np.float64)
        for suffix, label in ((".A", "attention"), (".F", "mlp")):
            branch = all_rows.get(row["name"] + suffix, {})
            for key in (
                "delta",
                "low",
                "high",
                "change_rms",
                "sim_low",
                "sim_high",
                "win_rate",
                "rgb_delta",
                "alpha_delta",
            ):
                row[label + "_" + key] = branch.get(key)
        blocks.append(row)
    assert len(heads) == 432 and len(blocks) == 26
    return metadata, heads, blocks


def head_name(layer: int, head: int) -> str:
    return f"B{layer + 1:02d}.H{head + 1:02d}"


def attention(path: Path) -> tuple[dict, dict, list[dict]]:
    with np.load(path) as raw:
        metrics = raw["metrics"].astype(np.float64)
        indices = np.arange(64)
        phase = (indices // 8 % 2) * 2 + indices % 2
        matching = phase[:, None] == phase[None, :]
        maps = raw["maps"].astype(float)

        def mass(selection: np.ndarray) -> np.ndarray:
            return maps[:, :, selection].sum(-1) / 64

        phase_mass = mass(matching)
        x = indices % 8
        y = indices // 8
        adjacent = (abs(x[:, None] - x[None, :]) <= 2) & (abs(y[:, None] - y[None, :]) <= 2)
        same_cell = (x[:, None] // 2 == x[None, :] // 2) & (y[:, None] // 2 == y[None, :] // 2)
        nearby = mass(matching & adjacent & ~same_cell)
        distant = mass(matching & ~adjacent)
        siblings = mass(same_cell & ~matching)
        weights = maps * matching
        weights /= weights.sum(-1, keepdims=True)
        effective = np.exp(-(weights * np.log(np.maximum(weights, 1.0e-25))).sum(-1)).mean(-1)
        labels = list(raw["scalar_names"])
        scalars = {str(key): metrics[..., j].mean(0) for j, key in enumerate(labels)}
        pairs = {
            str(key): raw["pairs"][..., j].mean(0, dtype=np.float64)
            for j, key in enumerate(raw["pair_names"])
        }
        sigma = raw["sigma"]
        mask = raw["mask"]
        description = dict(
            samples=len(set(raw["identities"])),
            draws=len(sigma),
            hff_active=int(mask.sum()),
            sources={s: int((raw["sources"] == s).sum()) for s in np.unique(raw["sources"])},
            shapes=len(np.unique(raw["sizes"], axis=0)),
            max_reconstruction_discrepancy=metrics[..., labels.index("sdpa_error")].max(),
        )
    scalars.update(
        same_phase=phase_mass,
        same_adjacent=nearby,
        same_distant=distant,
        other_slots=siblings,
        mean_map_effective_same=effective,
    )
    np.testing.assert_allclose(phase_mass, scalars["self"] + nearby + distant, atol=3.0e-7)
    target = phase_mass > 0.90
    if target.any():
        description["strongest"] = {
            k: float(scalars[k][target].mean())
            for k in (
                "same_phase",
                "self",
                "same_adjacent",
                "same_distant",
                "other_slots",
                "mean_map_effective_same",
            )
        }
    description["same_phase_above_90"] = int((phase_mass > 0.9).sum())
    for label, value in scalars.items():
        description[label] = np.quantile(value, [0, 0.5, 1])
    for cutoff in (0.95, 0.98, 0.99, 0.995):
        description[f"entropy_above_{cutoff}"] = int((scalars["entropy"] > cutoff).sum())
    description.update(
        per_layer_entropy=scalars["entropy"].mean(1),
        averaging_counts=(scalars["entropy"] > 0.99).sum(1),
        low_rank=int((scalars["rank"] < 2).sum()),
    )
    records = {}
    comparisons = []
    for layer in range(24):
        for head in range(18):
            name = head_name(layer, head)
            entry = {label: values[layer, head] for label, values in scalars.items()}
            for key, similarity in pairs.items():
                matches = similarity[layer, head].copy()
                matches[head] = -np.inf
                other = np.argmax(matches)
                entry[key] = matches[other]
                entry[key + "_with"] = head_name(layer, other)
            records[name] = entry
            for other in range(head + 1, 18):
                comparisons.append(
                    dict(
                        first=name,
                        second=head_name(layer, other),
                        **{key: matrix[layer, head, other] for key, matrix in pairs.items()},
                    )
                )
    for key in pairs:
        best = max(comparisons, key=lambda item: item[key])
        least = min(comparisons, key=lambda item: item[key])
        description[key] = dict(
            peak=best, minimum=least, over_95=sum(bool(item[key] > 0.95) for item in comparisons)
        )
    steps = {}
    groups = (
        [(str(round(float(v), 5)), sigma == v) for v in sorted(set(sigma), reverse=True)]
        if len(set(sigma)) <= 4
        else [("low", sigma < 0.5), ("high", sigma >= 0.5), ("active", mask), ("null", ~mask)]
    )
    for group, choose in groups:
        if not choose.any():
            continue
        sub = metrics[choose].mean(0)
        h = sub[..., labels.index("entropy")]
        steps[group] = dict(
            draws=choose.sum(),
            entropy=np.quantile(h, [0, 0.5, 1]),
            over_99=(h > 0.99).sum(),
            peak_sink=sub[..., labels.index("sink")].max(),
        )
        for layer in range(24):
            for head in range(18):
                records[head_name(layer, head)]["entropy_" + group] = h[layer, head]
    description["subgroups"] = steps
    return description, records, comparisons


def decoded(directory: Path) -> tuple[dict, list[dict]]:
    data = batches(directory, ("crops",))
    scores = data["results"]
    names = list(data["names"])
    measurements = directory.parent / directory.name.replace("rollout", "details")
    has_details = (measurements / f"batch_{len(scores) - 2:02d}.npz").exists()
    if has_details:
        details = batches(measurements)
        np.testing.assert_array_equal(details["indices"], data["indices"])
        np.testing.assert_array_equal(details["names"], data["names"])
        scores = np.concatenate([scores, details["scores"][..., None]], -1)
        data["columns"] = np.append(data["columns"], "crop_lpips")
    assert names[0] == "intact"
    weight = boot(len(scores))
    rows = []
    for index, name in enumerate(names):
        row = dict(name=str(name))
        for j, label in enumerate(data["columns"]):
            values = scores[:, index, j]
            row[label] = values.mean()
            change = values - scores[:, 0, j]
            row[label + "_delta"] = change.mean()
            if label in (
                "psnr",
                "low_res_mse",
                "gradient_error",
                "gradient_ratio",
                "crop_lpips",
                "crop_psnr",
            ):
                low, high = limits(change, weight)
                row[label + "_low"] = low
                row[label + "_high"] = high
        row["psnr_worse"] = int((scores[:, index, 0] < scores[:, 0, 0]).sum())
        if has_details:
            row["crop_lpips_worse"] = int((scores[:, index, -1] > scores[:, 0, -1]).sum())
        rows.append(row)
    if has_details and directory.name in ("rollout", "rollout_branches", "rollout_groups"):
        blocks = np.arange(1, 27 if directory.name == "rollout" else len(names))
        for column in ("psnr", "crop_lpips", "crop_psnr", "gradient_error"):
            series = scores[:, :, list(data["columns"]).index(column)]
            delta = series[:, blocks] - series[:, [0]]
            means = delta.mean(0)
            draws = weight @ delta
            se = draws.std(0, ddof=1)
            critical = np.quantile(
                np.max(np.abs(draws - means) / np.maximum(se, 1e-12), axis=1), 0.95
            )
            for index, row in enumerate(rows):
                row[column + "_sim_low"] = (
                    means[index - 1] - critical * se[index - 1] if index in blocks else None
                )
                row[column + "_sim_high"] = (
                    means[index - 1] + critical * se[index - 1] if index in blocks else None
                )
    return dict(samples=len(scores), intact=rows[0]), rows


def routing(data: dict) -> tuple[dict, list[dict]]:
    metadata, rows = score_trials(data)
    cases = {row["name"]: row for row in rows}
    near = [
        name.split("/")[1]
        for name in cases
        if name.startswith(("zero/B23.H", "zero/B24.H")) and "*" not in name
    ]
    assert len(near) == 22
    table = []
    for trial in cases:
        if not trial.startswith("zero/") or "*" in trial:
            continue
        name = trial.split("/")[1]
        row = dict(name=name, near_uniform=name in near)
        for method in ("zero", "uniform", "mean", "shift"):
            value = cases[f"{method}/{name}"]
            for key in ("delta", "low", "high", "sim_low", "sim_high", "change_rms", "win_rate"):
                row[method + "_" + key] = value[key]
        row["uniform_fraction"] = (row["uniform_change_rms"] / row["zero_change_rms"]) ** 2
        table.append(row)
    metadata["groups"] = {name: row for name, row in cases.items() if "*" in name or "+" in name}
    metadata["flat"] = {
        key: np.quantile([r[key] for r in table if r["near_uniform"]], [0, 0.5, 1])
        for key in ("zero_delta", "uniform_delta", "mean_delta", "shift_delta", "uniform_fraction")
    }
    scores = data["results"][..., :2] @ np.array([2 / 3, 1 / 3])
    names = list(data["names"])
    pair = scores[:, names.index("B03.H16+B03.H17")]
    singles = sum(scores[:, names.index(n)] for n in ("zero/B03.H16", "zero/B03.H17"))
    metadata["pair_interaction"] = mean_interval(pair - singles, boot(len(pair), data["sources"]))
    metadata["averaged_individual_edits"] = {}
    for method in ("zero", "mean", "uniform", "shift"):
        columns = [names.index(method + "/" + name) for name in near]
        avg = scores[:, columns].mean(1)
        metadata["averaged_individual_edits"][method] = mean_interval(
            avg, boot(len(avg), data["sources"])
        )
    return metadata, table


def phase_summary(data: dict, diagnostic: dict) -> tuple[dict, list[dict]]:
    metadata, values = score_trials(data)
    rows = {row["name"]: row for row in values}
    metadata["joint"] = {name.partition("/")[0]: row for name, row in rows.items() if "+" in name}
    n = len(data["sources"])
    weights = boot(n, data["sources"])
    scores = data["results"][..., :2] @ np.array([2 / 3, 1 / 3])
    by_method = {
        name.partition("/")[0]: scores[:, i] for i, name in enumerate(data["names"]) if "+" in name
    }
    for comparison in ("uniform", "opposite", "zero"):
        metadata[comparison + "_vs_same"] = mean_interval(
            by_method[comparison] - by_method["same"], weights
        )
    source = np.load(PRIMARY / "phase_sources.npz")
    signals = source["scores"]
    table = []
    for j, name in enumerate(source["names"]):
        row = dict(name=str(name), above_90=diagnostic[name]["same_phase"] > 0.90)
        for k, mode in enumerate(source["modes"]):
            for m, column in enumerate(source["columns"]):
                row[str(mode) + "_" + str(column)] = signals[:, k, j, m].mean(dtype=np.float64)
        for trial, values in rows.items():
            method, _, head = trial.partition("/")
            if head == name:
                for key in ("delta", "low", "high", "change_rms"):
                    row[method + "_" + key] = values[key]
        table.append(row)
    chosen = np.array([row["above_90"] for row in table])
    assert chosen.sum() == 7
    metadata["source_examples"] = len(signals)
    metadata["source_mass"] = {
        mode: {
            column: mean_interval(signals[:, j, chosen, k].mean(1), boot(len(signals)))
            for k, column in enumerate(source["columns"])
        }
        for j, mode in enumerate(source["modes"])
    }
    return metadata, table


def opacity_summary(data: dict) -> tuple[dict, list[dict]]:
    """Compare true RGBA and opaque pairs with the same source RGB, HFF and noise."""
    n = len(data["rows"])
    weights = boot(n)
    use = (data["edge_fraction"] > 0.002) & (data["edge_fraction"] < 0.998)
    metadata = dict(
        samples=n,
        valid_edges=int(use.sum()),
        share_edges=data["edge_fraction"].mean(),
        hff_active=int(data["mask"].sum()),
        intact_alpha=data["references"][..., 32:].mean((0, 2)),
    )
    rows = []
    for j, name in enumerate(data["names"]):
        row = dict(name=str(name))
        scores = data["results"][:, :, j].astype(np.float64)
        for label, idx in (("rgb", 0), ("alpha", 1)):
            for k, variant in enumerate(["native", "opaque"]):
                mean = scores[:, k, idx].mean()
                low, high = limits(scores[:, k, idx], weights)
                key = variant + "_" + label
                row.update(
                    {
                        key + "_delta": mean,
                        key + "_low": low,
                        key + "_high": high,
                        key + "_rms": np.sqrt(scores[:, k, idx + 2].mean()),
                    }
                )
                if label == "alpha":
                    for zone, nm in enumerate(["edge", "outside"]):
                        row[variant + "_" + nm + "_rms"] = np.sqrt(
                            data["regions"][use, k, j, zone].mean(dtype=float)
                        )
            diff = scores[:, 0, idx] - scores[:, 1, idx]
            lo, hi = limits(diff, weights)
            row.update(
                {label + "_gap": diff.mean(), label + "_gap_low": lo, label + "_gap_high": hi}
            )
        rows.append(row)
    return metadata, rows


def late_summary(data: dict) -> tuple[dict, list[dict], list[dict]]:
    """Evaluate the 17 heads together and compare exact and first-order softmax mixing."""
    metadata, rows = score_trials(data)
    diagnostic = data["diagnostics"]
    labels = list(data["columns"])
    records = []
    for i, j in enumerate(k for k in range(18) if k != 1):
        row = {"name": head_name(23, j)}
        for k, attr in enumerate(labels):
            row[str(attr)] = np.mean(diagnostic[:, i, k], dtype=np.float64)
        row["linear_relative_error"] = (row["linear_error"] / row["deviation_power"]) ** 0.5
        row["deviation_to_full"] = (row["deviation_power"] / row["full_power"]) ** 0.5
        records.append(row)
    scores = data["results"][..., :2] @ np.array([2 / 3, 1 / 3])
    weights = boot(len(scores), data["sources"])
    cases = {str(name): scores[:, i] for i, name in enumerate(data["names"])}
    metadata["versus_uniform"] = {
        k: mean_interval(cases[k] - cases["uniform"], weights)
        for k in ("exact", "zero", "linear", "content", "deviation", "swap")
    }
    metadata["variation"] = mean_interval(
        diagnostic[:, :, labels.index("variation")].mean(1), weights
    )
    metadata["linear_relative_error"] = (
        diagnostic[:, :, labels.index("linear_error")].mean()
        / diagnostic[:, :, labels.index("deviation_power")].mean()
    ) ** 0.5
    return metadata, rows, records


def alpha_summary(data: dict) -> tuple[dict, list[dict]]:
    """Assess complete mask sampling against the full-resolution teacher-decoded opacity."""
    results = data["results"].astype(float)
    valid = data["edge_fraction"] > 0
    weights = boot(len(results))
    boundary_weights = boot(int(valid.sum()))
    assert data["names"][0] == "intact"
    metadata = dict(
        samples=len(results),
        with_boundaries=int(valid.sum()),
        mean_share=data["edge_fraction"].mean(),
    )
    rows = []
    for i, name in enumerate(data["names"]):
        row = dict(name=str(name))
        for j, column in enumerate(data["columns"]):
            chosen = valid if column == "edge_mae" else np.ones(len(results), dtype=bool)
            change = results[chosen, i, j] - results[chosen, 0, j]
            low, high = limits(change, boundary_weights if column == "edge_mae" else weights)
            row[column] = results[chosen, i, j].mean()
            row[column + "_delta"] = change.mean()
            row[column + "_low"] = low
            row[column + "_high"] = high
            row[column + "_worse"] = (change > 0).sum()
        rows.append(row)
    if len(rows) == 28:
        for j, column in enumerate(data["columns"]):
            if column not in ("mae", "edge_mae"):
                continue
            use = valid if column == "edge_mae" else np.ones(len(results), bool)
            draws = boundary_weights if column == "edge_mae" else weights
            change = results[use, 1:27, j] - results[use, :1, j]
            if column == "mae":
                relative = (draws @ change) / (draws @ results[use, :1, j]) * 100
                low, high = np.quantile(relative, [0.025, 0.975], axis=0)
                for k, record in enumerate(rows):
                    record["mae_percent"] = 100 * record["mae_delta"] / rows[0]["mae"]
                    record["mae_percent_low"] = low[k - 1] if 0 < k < 27 else None
                    record["mae_percent_high"] = high[k - 1] if 0 < k < 27 else None
            sampled = draws @ change
            standard_error = sampled.std(0, ddof=1)
            critical = np.quantile(
                np.max(
                    np.abs(sampled - change.mean(0)) / np.maximum(1e-12, standard_error), axis=1
                ),
                0.95,
            )
            for k, record in enumerate(rows):
                eligible = 0 < k < 27
                record[column + "_sim_low"] = (
                    record[column + "_delta"] - critical * standard_error[k - 1]
                    if eligible
                    else None
                )
                record[column + "_sim_high"] = (
                    record[column + "_delta"] + critical * standard_error[k - 1]
                    if eligible
                    else None
                )
    return metadata, rows


def alpha_validation() -> tuple[dict, list[dict]]:
    """Paired uncertainty for the disjoint test bank under different sampler choices."""
    records = []
    original = batches(PRIMARY / "opacity", ("opacity", "changes"))
    metadata = {}
    for weight in ("ema", "raw"):
        data = batches(ROOT / f"h20_{weight}" / "alpha_verify")
        count = len(data["rows"])
        assert count == 64 and not set(data["rows"]) & set(original["rows"])
        if weight == "ema":
            ids = data["rows"]
        else:
            np.testing.assert_array_equal(ids, data["rows"])
        valid = data["edge_fraction"] > 0
        metadata[weight] = dict(samples=count, with_boundaries=valid.sum())
        weights = boot(count)
        edges = boot(int(valid.sum()))
        modes = data["modes"][0]
        assert np.all(data["modes"] == modes)
        flow = data["flow"].astype(float)
        for k, mode in enumerate(modes):
            for i, name in enumerate(data["names"]):
                row = dict(weights=weight, mode=str(mode), name=str(name))
                for j, label in enumerate(data["columns"]):
                    chosen = valid if label == "edge_mae" else np.ones(count, bool)
                    values = data["results"][chosen, k, :, j].astype(float)
                    change = values[:, i] - values[:, 0]
                    low, high = limits(change, edges if label == "edge_mae" else weights)
                    if label == "seed_spread" and mode != "noise":
                        row[label] = row[label + "_delta"] = row[label + "_low"] = row[
                            label + "_high"
                        ] = None
                    else:
                        row[label] = values[:, i].mean()
                        row[label + "_delta"] = change.mean()
                        row[label + "_low"] = low
                        row[label + "_high"] = high
                    if label == "mae":
                        row["mae_improved"] = int((change < 0).sum())
                for col, component in enumerate(("rgb", "alpha")):
                    key = "flow_null_" + component
                    if mode == "default":
                        change = flow[:, i, col] - flow[:, 0, col]
                        row[key] = flow[:, i, col].mean()
                        row[key + "_delta"] = change.mean()
                        row[key + "_low"], row[key + "_high"] = limits(change, weights)
                    else:
                        row[key] = row[key + "_delta"] = row[key + "_low"] = row[key + "_high"] = (
                            None
                        )
                records.append(row)
    return metadata, records


def seed_variance() -> list[dict]:
    """Split two draws' mean alpha MSE exactly into half their squared difference and cross-error."""
    data = batches(PRIMARY / "alpha_verify")
    assert np.all(data["modes"][:, :2] == ["default", "noise"])
    columns = list(data["columns"])
    single = (data["results"][:, :2, :, columns.index("rmse")].astype(float) ** 2).mean(1)
    spread = data["results"][:, 1, :, columns.index("seed_spread")].astype(float) ** 2
    weights = boot(len(single))
    rows = []
    for index, name in enumerate(data["names"]):
        row = dict(name=str(name))
        for field, measure in [
            ("single", single),
            ("spread", spread),
            ("cross", single - spread),
            ("averaged", single - spread / 2),
        ]:
            effect = measure[:, index] - measure[:, 0]
            row[field] = measure[:, index].mean()
            row[field + "_delta"] = effect.mean()
            row[field + "_low"], row[field + "_high"] = limits(effect, weights)
        row["fraction"] = row["fraction_low"] = row["fraction_high"] = None
        if index > 0:
            denominator = weights @ (single[:, index] - single[:, 0])
            if np.all(denominator < 0):
                ratios = (weights @ (spread[:, index] - spread[:, 0])) / denominator
                row["fraction"] = row["spread_delta"] / row["single_delta"]
                row["fraction_low"], row["fraction_high"] = np.quantile(ratios, [0.025, 0.975])
        rows.append(row)
    return rows


def block_effects(
    blocks: list[dict], rgb: list[dict], alpha: list[dict], intact: float
) -> list[dict]:
    """Collect velocity, branch contributions and decoded image effects into one row per block."""
    color = {r["name"]: r for r in rgb}
    opacity = {r["name"]: r for r in alpha}
    table = [
        dict(
            name="intact",
            velocity_mse=intact,
            delta=0.0,
            relative_percent=0.0,
            sim_low=None,
            sim_high=None,
            attention_delta=None,
            mlp_delta=None,
            update_ratio=None,
            rgb_delta=0.0,
            alpha_delta=0.0,
        )
    ]
    for record in blocks:
        table.append(
            dict(
                name=record["name"],
                velocity_mse=intact + record["delta"],
                delta=record["delta"],
                relative_percent=record["percent"],
                sim_low=record["sim_low"],
                sim_high=record["sim_high"],
                attention_delta=record["attention_delta"],
                mlp_delta=record["mlp_delta"],
                update_ratio=record["relative_update"],
                rgb_delta=record["rgb_delta"],
                alpha_delta=record["alpha_delta"],
            )
        )
    for entry in table:
        key = entry["name"]
        for prefix, values, field in [
            ("axis_", color, "psnr"),
            ("axis_", color, "crop_lpips"),
            ("axis_", color, "gradient_ratio"),
            ("prism_", opacity, "mae"),
            ("prism_", opacity, "edge_mae"),
        ]:
            for suffix in ("", "_delta", "_low", "_high", "_sim_low", "_sim_high"):
                if field == "gradient_ratio" and suffix.startswith("_sim"):
                    continue
                entry[prefix + field + suffix] = values[key].get(field + suffix)
        entry["prism_mae_percent"] = 100 * opacity[key]["mae_delta"] / opacity["intact"]["mae"]
    return table


def joint_results(second: dict) -> tuple[dict, list[dict]]:
    """Apply fixed groups from the first half to the second, the visual panel and the opacity set."""
    groups = load(PRIMARY / "selection.json")["groups"]
    data = batches(PRIMARY / "groups")
    for key in ("rows", "sigma", "mask", "references", "hff", "variants"):
        np.testing.assert_array_equal(data[key], second[key])
    trial_sets = load(PRIMARY / "selection.json")
    assert trial_sets["negative"] == groups["negative"]
    metadata, trials = score_trials(data)
    color_meta, axis = decoded(PRIMARY / "rollout_groups")
    assert color_meta["samples"] == 30 and "crop_lpips" in axis[0]
    alpha = batches(PRIMARY / "alpha_groups", ("masks",))
    assert len(alpha["rows"]) == 96
    _, native = alpha_summary(alpha)
    assert len(trials) == 4 and len(axis) == 5 and len(native) == 6
    reference_color = batches(PRIMARY / "rollout", ("crops",))
    alternate_color = batches(PRIMARY / "rollout_groups", ("crops",))
    np.testing.assert_array_equal(reference_color["indices"], alternate_color["indices"])
    np.testing.assert_allclose(
        reference_color["results"][:, 0], alternate_color["results"][:, 0], rtol=0, atol=1e-7
    )
    reference_alpha = batches(PRIMARY / "alpha_decode", ("masks",))
    np.testing.assert_array_equal(reference_alpha["rows"], alpha["rows"])
    np.testing.assert_allclose(
        reference_alpha["results"][:, 0], alpha["results"][:, 0], rtol=0, atol=1e-7
    )
    individual = second["results"][..., :2] @ np.array([2 / 3, 1 / 3])
    joint = data["results"][..., :2] @ np.array([2 / 3, 1 / 3])
    names = list(second["names"])
    weights = boot(len(individual), second["sources"])
    records = []
    for j, (key, heads) in enumerate(groups.items()):
        case = trials[j]
        predicted = individual[:, [names.index(head) for head in heads]].sum(1)
        assert case["name"] == axis[j + 1]["name"] == native[j + 1]["name"] == "+".join(heads)
        record = dict(group=key, count=len(heads), **case)
        record["additive_estimate"] = predicted.mean()
        for field, v in mean_interval(joint[:, j] - predicted, weights).items():
            record["interaction_" + field] = v
        for source, fields in [
            (axis, ("psnr", "crop_lpips", "gradient_ratio", "low_res_mse")),
            (native, ("mae", "edge_mae")),
        ]:
            for attribute in fields:
                for suffix in ("_delta", "_low", "_high"):
                    record[attribute + suffix] = source[j + 1][attribute + suffix]
        records.append(record)
    return metadata, records


def feature_results(path: Path) -> list[dict]:
    choices = load(path / "chosen.json")["choices"]
    validation = np.load(path / "validation.npz")
    panel = np.load(path / "panel.npz")
    assert not set(load(path / "chosen.json")["indices"]) & set(validation["indices"])
    weights = boot(len(validation["indices"]))
    results = []
    for i, choice in enumerate(choices):
        j = choice["column"]
        values = validation["correlations"][:, 0, i, j]
        low, high = limits(values, weights)
        shifted = validation["shifted"][:, i, j]
        later = panel["correlations"][:, :, i, j].mean(0)
        row = dict(
            **choice,
            r=values.mean(),
            low=low,
            high=high,
            raw_test=validation["correlations"][:, 0, i, i].mean(),
            shifted=shifted.mean(),
            alternate=validation["correlations"][:, 1, i, j].mean(),
            reliability=validation["stability"][:, i].mean(),
            truth=validation["truth"][:, i, j].mean(),
            correct_sign=(np.sign(values) == np.sign(choice["discovery"])).sum(),
            panel_first=later[0],
            panel_second=later[2],
            panel_third=later[3],
            panel_last=later[4],
        )
        results.append(row)
    for path in sorted(ROOT.glob("h??_*/transfer.npz")):
        key = path.parent.name
        check = np.load(path)
        np.testing.assert_array_equal(check["indices"], validation["indices"])
        np.testing.assert_array_equal(check["names"], [row["name"] for row in results])
        for i, row in enumerate(results):
            j = row["column"]
            signed = check["correlations"][:, i, j].astype(float)
            difference = validation["correlations"][:, 0, i, j] * np.sign(
                row["discovery"]
            ) - signed * np.sign(row["discovery"])
            low, high = limits(difference, weights)
            row[key + "_r"] = signed.mean()
            row[key + "_aligned_gain"] = difference.mean()
            row[key + "_gain_low"] = low
            row[key + "_gain_high"] = high
    return results


def patch_examples(path: Path, features: list[dict]) -> list[dict]:
    """Rank 3x3-tile means by actual activation, taking the best patch from each image."""
    validation = np.load(path / "validation.npz")
    indices = validation["indices"]
    activity = validation["activity"][:, 1:-1, 1:-1]
    pooled = np.lib.stride_tricks.sliding_window_view(activity, (3, 3), axis=(1, 2)).mean((-2, -1))
    rows = []
    for col, feature in enumerate(features):
        if any(row["name"] == feature["name"] for row in rows):
            continue
        values = pooled[..., col]
        for side, sign in [("high", 1), ("low", -1)]:
            current = sign * values.reshape(len(values), -1)
            location = current.argmax(1)
            strongest = current.max(1).argsort()[::-1][:6]
            for rank, example in enumerate(strongest, 1):
                y, x = np.unravel_index(location[example], values.shape[1:])
                rows.append(
                    dict(
                        name=feature["name"],
                        side=side,
                        rank=rank,
                        axis=indices[example],
                        x=16 * (x + 1),
                        y=16 * (y + 1),
                        width=48,
                        activation=values[example, y, x],
                    )
                )
    return rows


def transform_results(path: Path, features: list[dict]) -> None:
    tuning = np.load(path / "tuning.npz")
    paired = np.load(path / "transform.npz")
    effects = np.load(path / "effects.npz")
    np.testing.assert_array_equal(paired["indices"], effects["indices"])
    weights = boot(len(paired["indices"]))
    for i, row in enumerate(features):
        surface = tuning["activity"][..., i].mean(2)
        shape = surface.max(1) - surface.min(1)
        best = np.argmax(shape)
        peak = surface[best]
        row.update(
            stripe_period=tuning["periods"][best],
            peak_angle=tuning["angles"][peak.argmax()],
            trough_angle=tuning["angles"][peak.argmin()],
            sweep_range=shape[best],
        )
        original, rotated, blur, contrast = paired["activity"][:, :, 1:-1, 1:-1, i].transpose(
            1, 0, 2, 3
        )
        targets = paired["fields"][:, :, 1:-1, 1:-1, i]
        for j, (label, group) in enumerate(
            [("rotation", rotated), ("blur", blur), ("contrast", contrast)], 1
        ):
            x = (group - original).reshape(len(original), -1)
            y = (targets[:, j] - targets[:, 0]).reshape(len(original), -1)
            if j == 1 and row["descriptor"] not in ("orientation", "diagonal"):
                row[label + "_r"] = None
                row[label + "_low"] = None
                row[label + "_high"] = None
            else:
                x = x - x.mean(1, keepdims=True)
                y = y - y.mean(1, keepdims=True)
                correlation = (x * y).sum(1) / np.maximum(
                    np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-12
                )
                low, high = limits(correlation, weights)
                row[label + "_r"] = correlation.mean()
                row[label + "_low"] = low
                row[label + "_high"] = high
            row[label + "_mean_change"] = (group - original).mean()
        pos = list(effects["names"]).index(row["name"])
        effect = effects["power"][:, pos, 1:-1, 1:-1]
        activity = abs(original - original.mean((1, 2), keepdims=True))
        bottom, top = np.quantile(activity, [0.2, 0.8], axis=(1, 2), keepdims=True)
        high_mean = np.array([v[m].mean() for v, m in zip(effect, activity >= top, strict=True)])
        low_mean = np.array([v[m].mean() for v, m in zip(effect, activity <= bottom, strict=True)])
        row.update(
            effect_rms=np.sqrt(effect.mean()),
            high_activity_rms=np.sqrt(high_mean.mean()),
            low_activity_rms=np.sqrt(low_mean.mean()),
            higher_effect=(high_mean > low_mean).sum(),
        )


def head_features(path: Path) -> tuple[dict, dict]:
    """Pick one signal and descriptor per head on discovery images, then freeze the choice and sign."""
    discovery = np.load(path / "discovery.npz")
    validation = np.load(path / "validation.npz")
    assert len(discovery["indices"]) == len(validation["indices"]) == 128
    assert not set(discovery["indices"]) & set(validation["indices"])
    columns = np.r_[0:4, 10:16]

    def selected(data: np.ndarray) -> np.ndarray:
        return data[..., columns].reshape(len(data), 432, 20).astype(np.float64)

    means = selected(discovery["correlations"]).mean(0)
    winner = np.argmax(abs(means), axis=1)
    col = np.arange(len(winner))
    known = means[col, winner]
    signals = winner // 10
    feature = winner % 10
    descriptors = discovery["columns"][columns[feature]]
    values = selected(validation["correlations"])[:, col, winner]
    null = selected(validation["shifted"])[:, col, winner]
    assert np.max(abs(values)) <= 1
    signed = values * np.sign(known)
    estimate = signed.mean(0)
    bootstraps = boot(len(values)) @ signed
    se = bootstraps.std(0, ddof=1)
    critical = np.quantile(
        np.abs((bootstraps - estimate) / np.maximum(1e-12, se)).max(axis=1), 0.95
    )
    lower = estimate - critical * se
    contrasts = signed - np.abs(null)
    difference = signed - np.sign(known) * null
    weights = boot(len(difference))
    difference_mean = difference.mean(0)
    tests = weights @ difference
    scale = tests.std(0, ddof=1)
    multiplier = np.quantile(
        np.max(np.abs(tests - difference_mean) / np.maximum(1e-12, scale), axis=1), 0.95
    )
    better = difference_mean > multiplier * scale
    labels = ["concentration", "output RMS"]
    metadata = dict(
        samples=len(values),
        simultaneous_critical=critical,
        confirmed=int((lower > 0).sum()),
        greater_than_shifted=int((better & (lower > 0)).sum()),
        greater_than_absolute_shifted=int((contrasts.mean(0) > 0).sum()),
        median_test=np.median(estimate),
        median_shift=np.median(np.abs(null.mean(0))),
        signals={label: int((signals == k).sum()) for k, label in enumerate(labels)},
        descriptors={str(key): int((descriptors == key).sum()) for key in np.unique(descriptors)},
    )
    output = {}
    for index in range(len(winner)):
        name = head_name(*divmod(index, 18))
        output[name] = dict(
            map_signal=labels[signals[index]],
            map_feature=int(feature[index]),
            map_descriptor=str(descriptors[index]),
            map_discovery=known[index],
            map_r=values[:, index].mean(),
            map_shifted=null[:, index].mean(),
            map_low=values[:, index].mean() - critical * se[index],
            map_high=values[:, index].mean() + critical * se[index],
            map_confirmed=int(lower[index] > 0),
            map_minus_shift=difference_mean[index],
            map_minus_shift_low=difference_mean[index] - multiplier * scale[index],
        )
    return metadata, output


def offset_summary() -> tuple[dict, list[dict], list[dict]]:
    """Compare fixed spatial alternatives against zero, and factor actual outputs by position."""
    data = batches(PRIMARY / "offsets")
    metadata, rows = score_trials(data)
    assert metadata["samples"] == 64 and set(metadata["sources"].values()) == {16}
    names = list(data["names"])
    changes = data["results"][..., :2] @ np.array([2 / 3, 1 / 3])
    weights = boot(len(changes), data["sources"])
    by_name = {key: changes[:, i] for i, key in enumerate(names)}
    reference = weights @ by_name["zero"]
    assert np.all(reference > 0)
    for j, row in enumerate(rows):
        resamples = weights @ changes[:, j]
        low, high = np.quantile(1 - resamples / reference, [0.025, 0.975])
        row.update(
            retained=1 - changes[:, j].mean() / by_name["zero"].mean(),
            retained_low=low,
            retained_high=high,
        )
    pairs = [
        ("same", "uniform"),
        ("opposite", "same"),
        ("other_cells", "same"),
        ("restrict", "same"),
        ("empirical", "same"),
        ("empirical_same", "same"),
        ("empirical_same", "empirical"),
        ("empirical", "restrict"),
        ("spaced3", "box3"),
        ("spaced3", "box5"),
        ("spaced5", "spaced3"),
        ("spaced5", "same"),
        ("spaced3", "same"),
        ("spaced5", "empirical"),
        ("mean_phase", "mean"),
        ("mean_cell", "mean"),
        ("mean_phase", "mean_cell"),
        ("fixed_phase", "mean_phase"),
        ("additive", "mean_phase"),
        ("drop_phase", "drop_cell"),
        ("replace_phase", "drop_phase"),
    ]
    metadata["paired"] = {
        left + "_minus_" + right: mean_interval(by_name[left] - by_name[right], weights)
        for left, right in pairs
    }
    calibration = np.load(PRIMARY / "offsets" / "calibration.npz")
    assert len(calibration["rows"]) == 96
    assert not set(calibration["rows"]) & set(data["rows"])
    np.testing.assert_array_equal(data["columns"], ["mean", "phase", "cell", "interaction"])
    offsets = data["offsets"].astype(float)
    power = data["powers"].astype(float)
    assert power.shape == (64, 7, 4)
    np.testing.assert_allclose((offsets**2).mean((2, 3, 4)), power[..., 1], atol=1e-7, rtol=1e-6)
    fractions = power[:, :, 1:] / power[:, :, 1:].sum(2, keepdims=True)
    calibrated = calibration["offsets"].astype(float).mean(0)
    inner = (offsets * calibrated).sum((2, 3, 4))
    cosine = inner / np.sqrt((offsets**2).sum((2, 3, 4)) * (calibrated**2).sum((1, 2, 3)))
    cross_error = ((offsets - calibrated) ** 2).mean((2, 3, 4))
    records = []
    for i, name in enumerate(calibration["heads"]):
        current = dict(
            name=str(name),
            prototype_cosine=cosine[:, i].mean(),
            prototype_r2=1 - cross_error[:, i].mean() / power[:, i, 1].mean(),
        )
        for j, key in enumerate(data["columns"]):
            current[f"{key}_power"] = power[:, i, j].mean()
            if j:
                current[f"{key}_share"] = fractions[:, i, j - 1].mean()
        records.append(current)
    metadata["factor_shares"] = {
        str(name): mean_interval(fractions[:, :, j].mean(1), weights)
        for j, name in enumerate(data["columns"][1:])
    }
    metadata["prototype_cosine"] = mean_interval(cosine.mean(1), weights)
    metadata["prototype_r2"] = 1 - cross_error.mean() / power[:, :, 1].mean()
    return metadata, rows, records


def relative_summary() -> tuple[dict, list[dict]]:
    """Compare fixed logit priors, conditional on the standard content projections."""
    from scipy.special import softmax

    data = batches(PRIMARY / "relative")
    other = batches(PRIMARY / "offsets")
    for key in ("rows", "sigma", "mask", "sizes", "references", "variants"):
        np.testing.assert_array_equal(other[key], data[key])
    metadata, rows = score_trials(data)
    with np.load(PRIMARY / "relative" / "templates.npz") as file:
        np.testing.assert_array_equal(file["names"], data["names"])
        templates = file["templates"].reshape(len(rows), -1).astype(float)
        original = file["bias"].astype(float)
        indices = file["indices"]
    probability = softmax(original[:, indices], axis=-1)
    ids = np.arange(64)
    slot = 2 * (ids // 8 % 2) + ids % 2
    same = slot[:, None] == slot[None, :]

    def bias_mass(attention: np.ndarray) -> float:
        return float(attention[..., same].sum(-1).mean() / 64)

    def divergence(other: np.ndarray) -> float:
        return float((probability * (np.log(probability) - np.log(other))).sum(-1).mean())

    metadata["original_bias_mass"] = bias_mass(probability)
    mass = metadata["original_bias_mass"]
    metadata["fitted_same_bias"] = float(np.log(3 * mass / (1 - mass)))
    metadata["uniform_kl"] = divergence(np.full_like(probability, 1 / 64))
    changes = data["results"][..., :2] @ np.array([2 / 3, 1 / 3])
    zero = other["results"][:, list(other["names"]).index("zero"), :2] @ np.array([2 / 3, 1 / 3])
    weights = boot(len(changes), data["sources"])
    ref = weights @ zero
    for j, row in enumerate(rows):
        logits = templates[j][indices]
        if row["name"] == "subtract_150":
            logits = logits + original[:, indices]
        proposed = softmax(logits, axis=-1)
        change = weights @ changes[:, j]
        low, high = np.quantile(1 - change / ref, [0.025, 0.975])
        row.update(
            bias_mass=bias_mass(proposed),
            bias_kl=divergence(proposed),
            kl_reduction=1 - divergence(proposed) / metadata["uniform_kl"],
            retained=1 - changes[:, j].mean() / zero.mean(),
            retained_low=low,
            retained_high=high,
        )
    methods = {key: changes[:, i] for i, key in enumerate(data["names"])}
    metadata["weak_minus_zero"] = mean_interval(
        methods["soft_075"] - methods["remove_bias"], weights
    )
    metadata["vs_soft_150"] = {
        key: mean_interval(loss - methods["soft_150"], weights)
        for key, loss in methods.items()
        if key != "soft_150"
    }
    return metadata, rows


def head_counts(heads: dict) -> dict:
    return dict(
        positive=sum(r["delta"] > 0 for r in heads.values()),
        ci_positive=sum(r["low"] > 0 for r in heads.values()),
        ci_negative=sum(r["high"] < 0 for r in heads.values()),
        simultaneous_positive=sum(r["sim_low"] > 0 for r in heads.values()),
        simultaneous_negative=sum(r["sim_high"] < 0 for r in heads.values()),
        sign_holm=sum(r["sign_holm"] < 0.05 for r in heads.values()),
        token_positive=sum(r["token_delta"] > 0 for r in heads.values()),
        token_simultaneous_positive=sum(r["token_sim_low"] > 0 for r in heads.values()),
        token_simultaneous_negative=sum(r["token_sim_high"] < 0 for r in heads.values()),
        both_weightings_positive=sum(
            r["sim_low"] > 0 and r["token_sim_low"] > 0 for r in heads.values()
        ),
        both_weightings_negative=sum(
            r["sim_high"] < 0 and r["token_sim_high"] < 0 for r in heads.values()
        ),
        all_affected=sum(r["min_change_rms"] > 0 for r in heads.values()),
    )


def combined_trials(first: dict, second: dict) -> dict:
    """Combine disjoint, source-balanced samples with identical interventions."""
    np.testing.assert_array_equal(first["names"], second["names"])
    assert not set(first["rows"]) & set(second["rows"])
    return {k: v if k == "names" else np.concatenate([v, second[k]]) for k, v in first.items()}


def assemble(preview: bool) -> None:
    tables = ROOT / ("preview" if preview else "tables")
    description = {}
    pilot = batches(PRIMARY / "main")
    assert len(pilot["rows"]) == 64
    description["main"], _, controls = ablations(pilot)
    save_table(tables / "crop_blocks.csv", controls)
    first = batches(PRIMARY / "full")
    if not preview:
        assert len(first["rows"]) == 128
    combined = first
    repeat = PRIMARY / "confirm"
    splits = {}
    if (repeat / "batch_0735.npz").exists():
        second = batches(repeat)
        assert len(second["rows"]) == len(first["rows"]) == 128
        combined = combined_trials(first, second)
        for key, trials in [("first", first), ("second", second)]:
            meta, tests, blocks = ablations(trials)
            meta["head_counts"] = head_counts(tests)
            description[key] = meta
            splits[key] = {**tests, **{r["name"]: r for r in blocks}}
    description["full"], heads, blocks = ablations(combined)
    description["head_counts"] = head_counts(heads)
    for row in [*blocks, *heads.values()]:
        for key, trials in splits.items():
            original = trials[row["name"]]
            for column in ("delta", "low", "high", "sim_low", "sim_high", "win_rate"):
                row[key + "_" + column] = original[column]
    if splits:
        description["head_counts"].update(
            both_positive=sum(
                r["first_delta"] > 0 and r["second_delta"] > 0 for r in heads.values()
            ),
            both_negative=sum(
                r["first_delta"] < 0 and r["second_delta"] < 0 for r in heads.values()
            ),
        )
    save_table(tables / "blocks.csv", blocks)
    description["attention"] = {}
    for key, path in [
        ("mixed", PRIMARY / "attention_main.npz"),
        ("axis", PRIMARY / "attention_axis.npz"),
        ("h20_raw", ROOT / "h20_raw" / "attention_main.npz"),
        ("h12", ROOT / "h12_ema" / "attention_main.npz"),
        ("h01", ROOT / "h01_ema" / "attention_main.npz"),
        ("h24", ROOT / "h24_ema" / "attention_main.npz"),
    ]:
        if (preview or key == "h24") and not path.exists():
            continue
        meta, entries, pairs = attention(path)
        description["attention"][key] = meta
        if key == "mixed":
            save_table(tables / "pairs.csv", pairs)
        for name, row in entries.items():
            reduced = {
                k: v
                for k, v in row.items()
                if k.startswith("entropy")
                or k in ("projected_rms", "rank", "output_cka", "sink", "window_js", "same_phase")
            }
            heads[name].update(
                row if key == "mixed" else {key + "_" + k: v for k, v in reduced.items()}
            )
    if not preview or (PRIMARY / "head_features" / "examples.npz").exists():
        description["head_features"], matches = head_features(PRIMARY / "head_features")
        for name, values in matches.items():
            heads[name].update(values)
    for mode, folder, key in (
        ("mean", PRIMARY / "mean", "mean"),
        ("raw", ROOT / "h20_raw" / "confirm", "raw"),
    ):
        if (preview or mode == "mean") and not (folder / "batch_0735.npz").exists():
            continue
        extra = batches(folder)
        assert len(extra["rows"]) == 128
        assert not set(extra["rows"]) & set(first["rows"])
        if splits:
            for label in ("rows", "sigma", "mask", "hff", "sizes"):
                np.testing.assert_array_equal(extra[label], second[label])
            if mode == "mean":
                np.testing.assert_array_equal(extra["references"], second["references"])
        meta, rows = score_trials(extra, np.array([".H" in n for n in extra["names"]]))
        target = {r["name"]: r for r in rows if ".H" in r["name"]}
        assert set(target) == set(load(PRIMARY / "selection.json")[key])
        if splits and mode == "mean":
            index = list(second["names"])
            zero = second["results"][:, [index.index(h) for h in extra["names"]], :2]
            gap = (extra["results"][..., :2].astype(float) - zero) @ np.array([2 / 3, 1 / 3])
            low, high = limits(gap, boot(len(gap), second["sources"]))
            for j, name in enumerate(extra["names"]):
                target[name].update(
                    zero_delta=splits["second"][name]["delta"],
                    mean_minus_zero=gap[:, j].mean(),
                    gap_low=low[j],
                    gap_high=high[j],
                )
        meta["head_counts"] = head_counts(target)
        description[mode] = meta
        save_table(tables / (mode + "_heads.csv"), list(target.values()))
        if mode == "raw":
            save_table(tables / "raw_blocks.csv", [r for r in rows if ".H" not in r["name"]])
        for name, row in heads.items():
            chosen = target.get(name, {})
            for column in ("delta", "low", "high", "sim_low", "sim_high", "win_rate", "change_rms"):
                row[mode + "_" + column] = chosen.get(column)
    save_table(tables / "heads.csv", list(heads.values()))
    if not preview or (PRIMARY / "opacity").is_dir():
        opacity_data = batches(PRIMARY / "opacity", ("opacity", "changes"))
        if not preview:
            assert len(opacity_data["rows"]) == 96
        description["opacity"], rows = opacity_summary(opacity_data)
        save_table(tables / "opacity.csv", rows)
    if not preview or (PRIMARY / "alpha_decode" / "batch_0095.npz").exists():
        decoded_opacity = batches(PRIMARY / "alpha_decode", ("masks",))
        assert len(decoded_opacity["rows"]) == 96
        np.testing.assert_array_equal(decoded_opacity["rows"], opacity_data["rows"])
        description["alpha_decode"], rows = alpha_summary(decoded_opacity)
        save_table(tables / "alpha_decode.csv", rows)
    if not preview or (PRIMARY / "alpha_blocks" / "batch_0095.npz").exists():
        opacity_blocks = batches(PRIMARY / "alpha_blocks", ("masks",))
        assert len(opacity_blocks["rows"]) == 96 and len(opacity_blocks["names"]) == 28
        np.testing.assert_array_equal(opacity_blocks["rows"], decoded_opacity["rows"])
        np.testing.assert_allclose(
            opacity_blocks["results"][:, [0, -1]],
            decoded_opacity["results"][:, [0, -1]],
            rtol=0,
            atol=1e-7,
        )
        description["alpha_blocks"], alpha_rows = alpha_summary(opacity_blocks)
        save_table(tables / "alpha_blocks.csv", alpha_rows)
    if not preview or (ROOT / "h20_raw" / "alpha_verify" / "batch_0063.npz").exists():
        description["alpha_test"], rows = alpha_validation()
        save_table(tables / "alpha_test.csv", rows)
        save_table(tables / "alpha_variance.csv", seed_variance())
    if not preview or (PRIMARY / "late" / "batch_0095.npz").exists():
        other = batches(PRIMARY / "late")
        assert len(other["rows"]) == 96
        description["late"], rows, records = late_summary(other)
        save_table(tables / "late_edits.csv", rows)
        save_table(tables / "late_signals.csv", records)
    if not preview or (PRIMARY / "phase").is_dir():
        data = batches(PRIMARY / "phase")
        if not preview:
            assert len(data["rows"]) == 64
        description["phase"], table = phase_summary(data, heads)
        save_table(tables / "phase.csv", table)
    if not preview or (PRIMARY / "offsets" / "batch_0063.npz").exists():
        description["offsets"], table, terms = offset_summary()
        assert [r["name"] for r in terms] == [
            name for name, row in heads.items() if row["same_phase"] > 0.90
        ]
        save_table(tables / "offsets.csv", table)
        save_table(tables / "offset_components.csv", terms)
    if not preview or (PRIMARY / "relative" / "batch_0063.npz").exists():
        description["relative"], table = relative_summary()
        save_table(tables / "relative.csv", table)
    if not preview or (PRIMARY / "routing").is_dir():
        data = batches(PRIMARY / "routing")
        if not preview:
            assert len(data["rows"]) == 64
        description["routing"], table = routing(data)
        save_table(tables / "routing.csv", table)
    if not preview or (PRIMARY / "rollout").is_dir():
        description["rollout"], table = decoded(PRIMARY / "rollout")
        if not preview:
            assert description["rollout"]["samples"] == 30 and len(table) == 41
            assert "crop_lpips" in table[0], "Run details.py after the full rollout"
            assert [r["name"] for r in table[1:27]] == [r["name"] for r in blocks]
        save_table(tables / "decoded.csv", table)
        if "alpha_blocks" in description and "crop_lpips" in table[0]:
            combined_effects = block_effects(
                blocks, table, alpha_rows, description["full"]["baseline"]["mean"]
            )
            save_table(tables / "block_effects.csv", combined_effects)
    if not preview or (PRIMARY / "details_branches" / "batch_28.npz").exists():
        description["branch_rollout"], branches = decoded(PRIMARY / "rollout_branches")
        assert len(branches) == 8 and "crop_lpips" in branches[0]
        for row in branches:
            if row["name"] in ("intact", "B24.A"):
                other = next(v for v in table if v["name"] == row["name"])
                np.testing.assert_allclose(other["psnr"], row["psnr"], rtol=0, atol=1e-6)
        save_table(tables / "branches.csv", branches)
    if not preview or (ROOT / "h20_raw" / "rollout_intact" / "batch_28.npz").exists():
        description["raw_panel"], _ = decoded(ROOT / "h20_raw" / "rollout_intact")
        assert description["raw_panel"]["samples"] == 30
    path = PRIMARY / "features"
    if not preview or (path / "panel.npz").exists():
        features = feature_results(path)
        if not preview or (path / "effects.npz").exists():
            transform_results(path, features)
        if not preview:
            assert all(label + "_r" in features[0] for label in ("h01_ema", "h12_ema", "h20_raw"))
        save_table(tables / "features.csv", features)
        save_table(tables / "patches.csv", patch_examples(path, features))
    if splits and (PRIMARY / "details_groups" / "batch_28.npz").exists():
        description["joint"], rows = joint_results(second)
        save_table(tables / "joint.csv", rows)
    write(tables / "summary.json", description)
    print("Samples", description["full"]["samples"], "head tests", description["head_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    assemble(parser.parse_args().preview)
