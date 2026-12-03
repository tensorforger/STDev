"""
Prepares the residual bases of autoresearch_7 (no training, closed form or inference only).

    python research/ar07_mean_bases/prepare_bases.py fit-linear --task translator    # 3x3 least squares map -> bases/linear_<task>/fit.pt
    python research/ar07_mean_bases/prepare_bases.py statistics --task upscaler --base bilinear
    python research/ar07_mean_bases/prepare_bases.py cache --base run_0000            # mean run predictions on all rows -> cache.npy

`statistics` writes the per channel mean / std of the residual (target - base) over training rows plus the explained
variance (R2) of the base on training and validation rows: bases/<name>/statistics.pt (+ .json). `cache` runs the
mean model in bf16 exactly like inference and then computes its statistics. Several processes may run `cache` for
different bases at once (one per GPU via CUDA_VISIBLE_DEVICES).
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as functional
from core import (
    BASES_DIRECTORY,
    DEVICE,
    INFERENCE_DTYPE,
    SOURCE_CHANNELS,
    SOURCE_KEYS,
    TARGET_CHANNELS,
    TARGET_KEY,
    base_cache_path,
    base_statistics_path,
    build_fixed_base,
    is_learned_base,
    load_mean_model,
    load_run_config,
    open_array,
    split_rows,
    valid_rows,
)
from tqdm import tqdm

KERNEL_SIZE = 3
NUM_FIT_SAMPLES = 4000
NUM_STATISTICS_SAMPLES = 4000
BATCH_SIZE = 32
SEED = 0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit-linear", "statistics", "cache"])
    parser.add_argument("--task", choices=["translator", "upscaler"])
    parser.add_argument("--base")
    return parser.parse_args()


def load_rows(name: str, rows: np.ndarray) -> torch.Tensor:
    """
    returns:
        latents: [len(rows), ...], dtype: torch.float32, on DEVICE
    """
    return torch.from_numpy(np.stack([open_array(name)[row] for row in rows])).to(DEVICE).float()


def subsample(rows: np.ndarray, count: int) -> np.ndarray:
    return np.sort(np.random.default_rng(SEED).choice(rows, size=min(count, len(rows)), replace=False))


@torch.no_grad()
def fit_linear(task: str) -> None:
    """
    Least squares from the 3x3 source neighbourhood (+ bias) to the 2x2 target patch of the centre token.
    """
    training_rows, _ = split_rows()
    rows = subsample(training_rows, NUM_FIT_SAMPLES)
    features_count = SOURCE_CHANNELS[task] * KERNEL_SIZE**2 + 1
    gram = torch.zeros(features_count, features_count, dtype=torch.float64, device=DEVICE)
    cross = torch.zeros(features_count, 4 * TARGET_CHANNELS, dtype=torch.float64, device=DEVICE)
    for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"fit linear {task}"):
        batch_rows = rows[start : start + BATCH_SIZE]
        source = load_rows(SOURCE_KEYS[task], batch_rows)
        target = load_rows(TARGET_KEY, batch_rows)
        padded = functional.pad(source, [KERNEL_SIZE // 2] * 4, mode="replicate")
        features = functional.unfold(padded, KERNEL_SIZE).transpose(1, 2).flatten(0, 1)  # [B * h * w, C * k * k]
        features = torch.cat([features, torch.ones_like(features[:, :1])], dim=1).double()
        patches = functional.pixel_unshuffle(target, 2).flatten(2).transpose(1, 2).flatten(0, 1).double()
        gram += features.T @ features
        cross += features.T @ patches
    regularization = 1e-6 * gram.diagonal().mean() * torch.eye(features_count, dtype=torch.float64, device=DEVICE)
    weight = torch.linalg.solve(gram + regularization, cross).float().cpu()
    output_directory = BASES_DIRECTORY / f"linear_{task}"
    output_directory.mkdir(parents=True, exist_ok=True)
    torch.save({"kernel": KERNEL_SIZE, "weight": weight}, output_directory / "fit.pt")
    print(f"saved {output_directory / 'fit.pt'}", flush=True)


def accumulate(statistics: dict[str, torch.Tensor], target: torch.Tensor, base: torch.Tensor) -> None:
    residual = (target - base).double()
    for name, values in (("residual", residual), ("target", target.double())):
        statistics[f"{name}_sum"] = statistics.get(f"{name}_sum", 0) + values.sum(dim=(0, 2, 3))
        statistics[f"{name}_square_sum"] = statistics.get(f"{name}_square_sum", 0) + values.square().sum(dim=(0, 2, 3))
    statistics["count"] = statistics.get("count", 0) + residual.shape[0] * residual.shape[2] * residual.shape[3]


def finalize(statistics: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    count = statistics["count"]
    result = {}
    for name in ("residual", "target"):
        mean = statistics[f"{name}_sum"] / count
        result[f"{name}_mean"] = mean.float().cpu()
        result[f"{name}_std"] = (statistics[f"{name}_square_sum"] / count - mean.square()).sqrt().float().cpu()
    residual_energy = (statistics["residual_square_sum"] / count).sum()
    target_variance = (result["target_std"].double() ** 2).sum()
    result["r2"] = float(1.0 - residual_energy.cpu() / target_variance)
    return result


@torch.no_grad()
def compute_statistics(base: str, task: str, base_function: callable) -> None:
    """
    args:
        base_function: (rows [B]) -> (target [B, 32, 128, 128], base [B, 32, 128, 128])
    """
    training_rows, validation_rows = split_rows()
    summaries = {}
    for split, rows in (("train", subsample(training_rows, NUM_STATISTICS_SAMPLES)), ("validation", validation_rows)):
        statistics: dict[str, torch.Tensor] = {}
        for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"statistics {base} {split}"):
            target, latents_base = base_function(rows[start : start + BATCH_SIZE])
            accumulate(statistics, target, latents_base)
        summaries[split] = finalize(statistics)
    output = {
        "residual_mean": summaries["train"]["residual_mean"],
        "residual_std": summaries["train"]["residual_std"],
        "validation_residual_std": summaries["validation"]["residual_std"],
        "r2_train": summaries["train"]["r2"],
        "r2_validation": summaries["validation"]["r2"],
    }
    path = base_statistics_path(base, task)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, path)
    report = {
        "r2_train": output["r2_train"],
        "r2_validation": output["r2_validation"],
        "residual_std_mean_train": float(output["residual_std"].mean()),
        "residual_std_mean_validation": float(output["validation_residual_std"].mean()),
        "validation_to_train_std_ratio": float((output["validation_residual_std"] / output["residual_std"]).mean()),
    }
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(base, task, json.dumps(report, indent=2), flush=True)


@torch.no_grad()
def fixed_base_statistics(base: str, task: str) -> None:
    base_model = build_fixed_base(base, task).to(DEVICE)

    def base_function(rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return load_rows(TARGET_KEY, rows), base_model(load_rows(SOURCE_KEYS[task], rows))

    compute_statistics(base, task, base_function)


@torch.no_grad()
def cache_learned_base(base: str) -> None:
    """
    A single mean run predicts every row; a cross-fitted base "run_A+run_B" (trained on folds 0 / 1, fold = row % 2)
    predicts every training row with the model that did not see it (out of fold) and the validation rows with A.
    """
    run_names = base.split("+")
    config = load_run_config(run_names[0])
    models = [load_mean_model(name, INFERENCE_DTYPE) for name in run_names]
    if len(models) == 2:
        folds = [load_run_config(name).training_fold for name in run_names]
        if folds != [0, 1]:
            raise ValueError(f"cross-fitted base needs fold 0 and fold 1 runs, got {folds}")
    rows = valid_rows()
    _, validation_rows = split_rows()
    is_validation = np.isin(rows, validation_rows)
    target_shape = open_array(TARGET_KEY).shape
    path = base_cache_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name("cache_partial.npy")
    cache = np.lib.format.open_memmap(temporary_path, mode="w+", dtype=np.float16, shape=target_shape)
    for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"cache {base}"):
        batch_rows = rows[start : start + BATCH_SIZE]
        source = load_rows(SOURCE_KEYS[config.task], batch_rows)
        prediction = models[0](source)
        if len(models) == 2:
            use_second = torch.from_numpy((batch_rows % 2 == 0) & ~is_validation[start : start + BATCH_SIZE]).to(DEVICE)
            prediction = torch.where(use_second[:, None, None, None], models[1](source), prediction)
        cache[batch_rows] = prediction.half().cpu().numpy()
    cache.flush()
    del cache
    temporary_path.rename(path)
    cached = np.load(path, mmap_mode="r")

    def base_function(batch_rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        latents_base = torch.from_numpy(np.stack([cached[row] for row in batch_rows])).to(DEVICE).float()
        return load_rows(TARGET_KEY, batch_rows), latents_base

    compute_statistics(base, config.task, base_function)


def main() -> None:
    arguments = parse_arguments()
    if arguments.action == "fit-linear":
        fit_linear(arguments.task)
        fixed_base_statistics("linear", arguments.task)
    elif arguments.action == "statistics":
        fixed_base_statistics(arguments.base, arguments.task)
    elif arguments.action == "cache":
        if not is_learned_base(arguments.base):
            raise ValueError("cache needs a mean run name")
        cache_learned_base(arguments.base)


if __name__ == "__main__":
    main()
