"""
Directory layout shared by the pipeline runs (see `docs/storage.md`).
"""

from dataclasses import dataclass
from pathlib import Path

from stdev.paths import ONLINE_CACHE_DIRECTORY, TRAINING_RUNS_DIRECTORY


@dataclass(frozen=True)
class RunPaths:
    """
    Directory layout of one pipeline run. Training runs (pretrain, fine-tune, distillation) live under
    outputs/training/<run>, online data runs (rolling latent caches of a producer) under data/cache/online/<run>;
    both use the same layout, each uses only the entries it needs.
    """

    root: Path

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def benchmark_set(self) -> Path:
        return self.root / "benchmark_set"

    @property
    def statistics(self) -> Path:
        return self.root / "statistics"

    @property
    def high_frequency_quantiles(self) -> Path:
        return self.statistics / "high_frequency_quantiles.json"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def snapshots(self) -> Path:
        return self.root / "snapshots"

    @property
    def benchmarks(self) -> Path:
        return self.root / "benchmarks"

    @property
    def tensorboard(self) -> Path:
        return self.root / "tensorboard"

    @property
    def control(self) -> Path:
        return self.root / "control"

    @property
    def decay_request(self) -> Path:
        return self.control / "decay"

    @property
    def encoder_pause(self) -> Path:
        return self.control / "encoder_pause"

    @property
    def stop_request(self) -> Path:
        return self.control / "stop"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def producer_state(self) -> Path:
        return self.root / "producer_state.json"

    @property
    def producer_statistics(self) -> Path:
        return self.root / "producer_statistics.json"

    @property
    def warmup_done(self) -> Path:
        return self.root / "warmup_done"

    @property
    def training_done(self) -> Path:
        return self.root / "training_done"

    def create(self) -> None:
        for directory in (
            self.cache,
            self.benchmark_set,
            self.statistics,
            self.checkpoints,
            self.snapshots,
            self.benchmarks,
            self.tensorboard,
            self.control,
            self.logs,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def training_run_paths(run_name: str) -> RunPaths:
    """
    Pretrain / fine-tune / distillation run: checkpoints, tensorboard, snapshots, benchmarks, control files.
    """
    return RunPaths(TRAINING_RUNS_DIRECTORY / run_name)


def data_run_paths(run_name: str) -> RunPaths:
    """
    Online data run of a producer: rolling latent cache, benchmark set, producer state and statistics.
    """
    return RunPaths(ONLINE_CACHE_DIRECTORY / run_name)
