"""Measure latent-only generation and response to guidance on examples excluded from RF."""

import statistics

import torch
from safetensors.torch import load_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.cache import read_rows
from stdev.pipelines.ayvae.finetuning import batches
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor
from stdev.pipelines.ayvae.pretrain.config import write_json
from stdev.pipelines.ayvae.rf import ROOT, RUN, TEACHER_RUN, initial
from stdev.pipelines.ayvae.sampling import sample
from stdev.training.run_paths import training_run_paths


@torch.inference_mode()
def main() -> None:
    teacher, student = [
        Predictor(training_run_paths(run).snapshots / "final.safetensors", "ema")
        for run in (TEACHER_RUN, RUN)
    ]
    seen = {r.digest for r in read_rows(ROOT / "rows.jsonl")}
    sources = [
        (path, row)
        for block in batches(301)
        for path, row in block
        if row.digest not in seen and 8192 <= row.tokens <= 20480
    ]
    report = {}
    raw = torch.cat([teacher.low[:4].cuda(), teacher.alpha.expand(4, -1, -1, -1)], dim=1)
    for label, model, n, shift, correction in (
        ("teacher", teacher, 6, 1.25, 0.55),
        ("student", student, 1, 1.0, 0.0),
    ):
        for cfg in (1.0, 1.5):
            times = []
            for i in range(12):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                sample(
                    model.model,
                    raw,
                    model.statistics,
                    calls=n,
                    shift=shift,
                    correction=correction,
                    hff_value=0.6,
                    guidance=cfg,
                )
                end.record()
                end.synchronize()
                if i >= 2:
                    times.append(start.elapsed_time(end) / len(raw))
            report[f"{label}_{cfg}_ms"] = statistics.median(times)
    results = []
    for name in ("prism", "4klsdb", "danbooru", "relaion"):
        for path, row in [(p, r) for p, r in sources if r.name == name][:8]:
            low = load_file(path / (row.digest + ".safetensors"))["source"].float().cuda()
            noise = initial(row)
            outputs = []
            for model, n, shift, correction in ((teacher, 6, 1.25, 0.55), (student, 1, 1.0, 0.0)):
                pair = [
                    sample(
                        model.model,
                        low,
                        model.statistics,
                        calls=n,
                        shift=shift,
                        correction=correction,
                        hff_value=row.hff,
                        guidance=cfg,
                        initial_noise=lambda _: noise,
                    )
                    for cfg in (1.0, 1.5)
                ]
                outputs.append((pair[1] - pair[0]) / teacher.statistics["residual"])
            a, b = (x.flatten() for x in outputs)
            results.append(
                dict(
                    digest=row.digest,
                    dataset=name,
                    ratio=(b.norm() / a.norm()).item(),
                    cosine=torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
                )
            )
    assert len(results) == 32
    report["cosine"] = statistics.median(r["cosine"] for r in results)
    report["ratio"] = statistics.median(r["ratio"] for r in results)
    print(report, flush=True)
    write_json(ANALYSIS_OUTPUTS_DIRECTORY / RUN / "speed.json", dict(**report, results=results))


if __name__ == "__main__":
    main()
