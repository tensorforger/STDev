"""Verify the shared translator starting point and summarize the matched RGB swaps."""

import argparse
import json
import math
from statistics import mean, stdev

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
STUDY = RESEARCH_DIRECTORY / "ar12_taiga" / "matched_readouts.json"
LABELS = {"h3": "H3", "flux": "FLUX.2"}
RATES = {"lower": "6e−6", "higher": "2e−5"}


def collect() -> dict:
    """Bind matched runs to the earlier probe's per-crop codes before recording them."""
    records = {}
    for side, source in enumerate(LABELS):
        previous = json.loads(
            (OUTPUT / "transfer" / f"readouts_trajectory_{source}.json").read_bytes()
        )
        records[source] = {}
        for j, mode in enumerate(RATES):
            test = json.loads((OUTPUT / "transfer" / f"readouts_{mode}_{source}.json").read_bytes())
            direct = 208 + 2 * j + side
            expected = dict(
                velocity=[98 + side, "minute_0030"],
                fit=[98 + side, "initial"],
                both=[direct + 4, "model"],
                direct=[direct, "model"],
            )
            assert test["source"] == source and test["mode"] == mode and test["origins"] == expected
            assert all(previous[name] == test[name] for name in ("first", "seed", "count"))
            assert (test["first"], test["seed"], test["count"]) == (576, 2981, 37)
            views = test["rows"]
            for before, after in [
                ("code_fit", "code_fit"),
                ("code_halfway", "code_velocity"),
                ("target/velocity", "target/velocity"),
            ]:
                pairs = zip(previous["rows"][before], views[after], strict=True)
                for x, y in pairs:
                    if any(abs(v - y[k]) > 1.0e-5 for k, v in x.items()):
                        raise ValueError((source, mode, before, x, y))
            for idx in range(37):
                values = {views["code_" + name][idx]["base_rms"] for name in expected}
                assert len(values) == 1
            records[source][mode] = {
                key: test[key] for key in ("origins", "first", "count", "seed", "rows")
            }
    return records


def summary(rows: dict, name: str, field: str) -> float:
    """Average the 37 cropped scores at a fixed predictor and readout."""
    values = [r[field] for r in rows[name]]
    if len(values) != 37 or not all(math.isfinite(x) for x in values):
        raise ValueError(name)
    return mean(values)


def delta(rows: dict, a: str, b: str, field: str) -> tuple[str, int]:
    """Average a paired change and retain the count of strictly positive differences."""
    changes = [y[field] - x[field] for x, y in zip(rows[a], rows[b], strict=True)]
    assert len(changes) == 37
    places = 3 if field == "psnr" else 5
    return (
        f"{mean(changes):+.{places}f} ± {stdev(changes) / math.sqrt(len(changes)):.{places}f}",
        sum(x > 0 for x in changes),
    )


def render(data: dict) -> str:
    """Report changes before and after the RGB renderer on the diagnostic training crops."""
    lines = [
        "# Taiga · Matched predictor and RGB readout transfers",
        "",
        "Use the same 37 screened 4KLSDB training frames as the previous transfer checks. These are outside the 512 fit and 64 calibration rows. The probe uses each 1024² clean native mean as context, predicts a centered 384² area, and scores the central 256² RGB crop against the corresponding original. Use raw BF16 on CPU, no HFF, unit noise, seed 2981, four calls, shift 1.25 and correction 0.55. These crops are diagnostic. Use the full Axis measurements for comparison of decoders.",
        "",
        "All predictors start with the fit in 0098/99. The velocity-only row uses the raw checkpoint at minute 30. The direct route adapts on RGB for 30 minutes. The staged route includes the additional 30 minutes of velocity training. In the first table, code RMS compares each intermediate field with its clean Ay target. Fixed dB always uses the initial Ay High renderer. Own dB and LPIPS use the renderer trained alongside the predictor. The Ay target row renders the true intermediate field.",
        "",
        "| Source | Run | Training | RGB rate | Code RMS | Fixed dB | Own dB | Own LPIPS |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    swaps = []
    for i, (source, title) in enumerate(LABELS.items()):
        for mode, rate in RATES.items():
            test = data[source][mode]
            rows = test["rows"]
            if mode == "lower":
                reference = summary(rows, "target/velocity", "psnr")
                lpips = summary(rows, "target/velocity", "alex_lpips")
                lines.append(
                    f"| {title} | Ay | Clean target | — | 0 | {reference:.3f} | {reference:.3f} | {lpips:.5f} |"
                )
            for key, label in (
                ("fit", "Initial fit"),
                ("velocity", "Velocity only"),
                ("direct", "RGB only"),
                ("both", "Staged"),
            ):
                calibrated = key in ("fit", "velocity")
                if calibrated and mode == "higher":
                    continue
                run = test["origins"][key][0]
                own = key + ("/velocity" if calibrated else "/" + key)
                rgb_rate = "—" if calibrated else rate
                rms = summary(rows, "code_" + key, "final_rms")
                baseline = summary(rows, key + "/velocity", "psnr")
                psnr = summary(rows, own, "psnr")
                lpips = summary(rows, own, "alex_lpips")
                lines.append(
                    f"| {title} | {run:04d} | {label} | {rgb_rate} | {rms:.4f} | {baseline:.3f} | {psnr:.3f} | {lpips:.5f} |"
                )
                if not calibrated:
                    target = "both" if key == "direct" else "direct"
                    other = key + "/" + target
                    difference, _ = delta(rows, own, other, "psnr")
                    perceptual, worse = delta(rows, own, other, "alex_lpips")
                    swaps.append(
                        f"| {title} | {rate} | {run:04d} | {test['origins'][target][0]:04d} | {difference} | {perceptual} | {worse}/37 |"
                    )
    lines.extend(
        [
            "",
            "For each predictor, replace its own renderer with the other route's renderer at the same RGB learning rate. The predicted intermediate tensor is unchanged. Positive LPIPS changes and negative PSNR changes favor using the original paired renderer. Uncertainty is the paired standard error across crops. The last column counts LPIPS increases after the swap.",
            "",
            "| Source | RGB rate | Predictor | New renderer | Δ dB | Δ LPIPS | Higher LPIPS |",
            "|---|---|---|---|---:|---:|---:|",
            *swaps,
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        result = collect()
        if STUDY.exists() and json.loads(STUDY.read_bytes()) != result:
            raise ValueError("Preserve the original probes")
        STUDY.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    text = render(json.loads(STUDY.read_bytes()))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "taiga_readouts.md").write_text(text)
    print(text)
