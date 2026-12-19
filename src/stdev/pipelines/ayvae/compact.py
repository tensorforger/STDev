"""Shared online distillation data and AR11 structured student initialization."""

import random
from pathlib import Path

import torch
from safetensors.torch import save_file

from stdev.pipelines.ayvae.cache import Row, read, read_rows, write_rows
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor
from stdev.pipelines.ayvae.pretrain.config import read_json, write_json
from stdev.pipelines.ayvae.rf import RUN, TEACHER_RUN, condition, initial
from stdev.pipelines.ayvae.sampling import sample
from stdev.pipelines.ayvae.scaling import DATA
from stdev.pipelines.flux2.model import ModelConfig
from stdev.training.run_paths import training_run_paths

GEOMETRY = {100: (576, 16, 320, 512), 20: (256, 14, 192, 256)}
TAG = "ayvae_compact_v1"


def student_config(size: int, scales: tuple[float, ...]) -> ModelConfig:
    width, depth, source, dim = GEOMETRY[size]
    return ModelConfig(width, depth, 64, width * 4, dim, source, 2, scales)


def project(name: str, weight: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Map a parent tensor [G*D,...] to [G*d,...] by preserving all packed groups and slicing trailing dimensions."""
    count = (
        3
        if ".qkv." in name
        else 6
        if ".modulation." in name
        else 2
        if name.startswith("output_modulation.")
        else 1
    )
    if count > 1:
        weight = weight.unflatten(0, (count, -1))[:, : shape[0] // count].flatten(0, 1)
    result = weight[tuple(slice(0, n) for n in shape)]
    assert result.shape == shape
    return result.contiguous()


def pool(smoke: bool) -> Path:
    return Path("/dev/shm") / (TAG + ("_smoke" if smoke else ""))


def run(size: int, smoke: bool) -> str:
    return f"ayvae_s{size}m_v1" + ("_smoke" if smoke else "")


def source_rows(rank: int, smoke: bool) -> list[Row]:
    rows = [r for i in range(8) for r in read_rows(DATA / f"pool_{i}.jsonl")]
    assert len(rows) == len({r.digest for r in rows}) == 216200
    random.Random(3251).shuffle(rows)
    if smoke:
        rows.sort(key=lambda r: r.tokens, reverse=True)
        return rows[rank:12:3] + rows[3000 + rank : 3108 : 3]
    return rows[rank::3]


def assignments(rows: list[Row], seed: int) -> list[tuple[Row, str, bool, bool]]:
    """45/45/10 HFF, 45% CFG. Edge supplies 20%, with three quarters of Edge examples guided."""
    rng = random.Random(seed)
    n = len(rows)
    assert n % 40 == 0
    kinds = ["true"] * (9 * n // 20) + ["random"] * (9 * n // 20) + ["null"] * (n // 10)
    rng.shuffle(kinds)
    eligible = [i for i, k in enumerate(kinds) if k != "null"]
    guided = set(rng.sample(eligible, 9 * n // 20))
    edge = set()
    for subset, amount in [
        (list(guided), 3 * n // 20),
        ([i for i in range(n) if i not in guided], n // 20),
    ]:
        scores = {
            i: rng.random() ** (0.5 if rows[i].name in ("danbooru", "prism") else 1.0)
            for i in subset
        }
        edge.update(sorted(subset, key=scores.get, reverse=True)[:amount])
    return [(r, kinds[i], i in guided, i in edge) for i, r in enumerate(rows)]


@torch.inference_mode()
def generate(
    teachers: list[Predictor], folder: Path, row: Row, kind: str, guided: bool, edge: bool
) -> None:
    hff, guidance = condition(row, kind, guided)
    teacher = teachers[int(edge)]
    source = read(row)[0].contiguous()
    raw = source.float().cuda()
    stats = teacher.statistics
    high = sample(
        teacher.model,
        raw,
        stats,
        calls=6 if edge else 1,
        shift=1.25 if edge else 1.0,
        correction=0.55 if edge else 0.0,
        hff_value=hff,
        guidance=guidance,
        initial_noise=lambda _: initial(row),
    )
    base = torch.nn.functional.interpolate(
        (raw - stats["center"]) / stats["scale"],
        scale_factor=2,
        mode="bilinear",
        align_corners=False,
    )
    endpoint = ((high - base * stats["scale"] - stats["center"]) / stats["residual"]).half()
    assert endpoint.isfinite().all()
    save_file(
        dict(
            source=source,
            endpoint=endpoint.cpu().contiguous(),
            condition=torch.tensor([hff or 0.0, float(hff is not None), guidance]),
        ),
        folder / (row.digest + ".safetensors"),
    )


def produce(rank: int, smoke: bool) -> None:
    import shutil
    import time

    root = pool(smoke)
    root.mkdir(parents=True, exist_ok=True)
    owner = training_run_paths(TAG + ("_smoke" if smoke else ""))
    owner.create()
    rows = source_rows(rank, smoke)
    teachers = [
        Predictor(training_run_paths(r).snapshots / "final.safetensors", "ema")
        for r in (RUN, TEACHER_RUN)
    ]
    assert all(torch.equal(v, teachers[1].statistics[k]) for k, v in teachers[0].statistics.items())
    n = 40 if smoke else 160
    start = time.monotonic()
    pointer = root / f"ready{rank}.json"
    first = read_json(pointer).get("count", 0)
    for number in range(first, len(rows) // n):
        if (root / "done").exists():
            break
        folder = root / f"{rank}_{number}"
        folder.mkdir(exist_ok=True)
        batch = rows[number * n : (number + 1) * n]
        plan = assignments(batch, 9100 + rank + number * 3)
        for row, kind, guided, edge in plan:
            if (root / "done").exists():
                return
            generate(teachers, folder, row, kind, guided, edge)
        write_rows(folder / "rows.jsonl", batch)
        report = dict(
            count=number + 1,
            images=(number + 1) * n,
            rank=rank,
            seconds=time.monotonic() - start,
            tokens=sum(r.tokens for r in batch),
        )
        write_json(owner.root / f"manifest/{rank}_{number}.json", dict(**report, plan=plan))
        write_json(pointer, report)
        print(report, flush=True)
        if number >= 40:
            old = root / f"{rank}_{number - 40}"
            if old.is_dir():
                shutil.rmtree(old)
        if smoke:
            break
