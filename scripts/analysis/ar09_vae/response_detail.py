"""Audit the fixed-generation interventions and plot the effect of spatial detail on FID."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from response_plot import COLORS, INK, SUBTLE, heading, plt, save, style
from response_swap import BASE, CASES, REGIONS, ROOT, START, TRIALS, read, shelf, write_json

NAMES = (START, *TRIALS)
METHODS = (
    ("teacher", "0133 original"),
    ("student", "WiT alone"),
    ("match_power", "Match fine power"),
    ("teacher_coarse", "0133 coarse"),
    ("detail_shift", "0133 detail shifted 1 px"),
    ("detail_border", "0133 detail near border"),
    ("detail_center", "0133 detail in center"),
    ("teacher_detail", "0133 detail everywhere"),
)


def audit() -> dict:
    fixed = read(ROOT / "generation" / "summary.json")
    data = {}
    codes = set()
    teachers = set()
    draws = set()
    for name in NAMES:
        directory = shelf("cuda") / name
        rows = {}
        paired = read(directory / "swap_vs_student.json")["paired"]
        variants = set()
        for case in (*CASES, *REGIONS):
            record = read(directory / case / "metrics.json")
            assert record["case"] == case and record["device"] == "cuda" and record["name"] == name
            codes.add(record["codes"])
            teachers.add(record["teacher"])
            draws.add(record["dit"])
            variants.add(record["student"])
            if case in ("teacher", "student"):
                ref = fixed[BASE if case == "teacher" else name]
                assert abs(ref["fid"] - record["fid"]) < 0.01
                assert abs(ref["class_accuracy"] - record["class_accuracy"]) < 0.0005
            rows[case] = {
                k: record[k] for k in ("fid", "class_accuracy", "kid", "top_power_ratio", "sha256")
            }
            if case in paired:
                rows[case].update(paired[case])
        assert len(variants) == 1
        original = rows["teacher"]["fid"]
        student = rows["student"]["fid"]
        for row in rows.values():
            row["fraction_recovered"] = (student - row["fid"]) / (student - original)
        data[name] = rows
        print(
            name,
            *[round(rows[k]["fid"], 3) for k, _ in METHODS],
            round(rows["teacher_detail"]["fraction_recovered"], 4),
        )
    assert len(codes) == len(teachers) == len(draws) == 1
    write_json(
        ROOT / "detail_summary.json",
        dict(codes=codes.pop(), teacher=teachers.pop(), dit=draws.pop(), rows=data),
    )
    return data


def comparison(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 8.2), sharey=True)
    fig.subplots_adjust(left=0.226, right=0.965, top=0.73, bottom=0.193, wspace=0.13)
    heading(
        fig,
        "Which part of the image changes generation FID?",
        "3,925 identical latent samples   /   Imagenette 128²   /   0133 DiT, EMA, 24 Euler steps   /   Lower FID is better",
    )
    for col, (axis, name, title) in enumerate(
        zip(
            axes,
            (START, TRIALS[0]),
            ("0141   Starting decoder", "0144   After one hour, encoder frozen"),
            strict=True,
        )
    ):
        style(axis, title)
        axis.grid(axis="y", visible=False)
        axis.grid(axis="x", alpha=0.46)
        positions = np.arange(len(METHODS))[::-1]
        rows = data[name]
        ref, original = rows["teacher"]["fid"], rows["student"]["fid"]
        axis.axvline(original, color=COLORS[2], ls="--", alpha=0.7, lw=1.6)
        axis.set_yticks(positions, labels=[title for _, title in METHODS])
        axis.tick_params(axis="y", labelsize=11.6, pad=14)
        xmax = max(r["fid"] for n in (START, TRIALS[0]) for r in data[n].values())
        axis.set_xlim(ref - 1.6, xmax + 3.45)
        for y, (key, _) in zip(positions, METHODS, strict=True):
            score = rows[key]["fid"]
            shade = (
                COLORS[3]
                if key in ("teacher", "teacher_detail")
                else COLORS[2]
                if key in ("student", "match_power")
                else COLORS[0]
            )
            axis.plot(
                [ref, score], [y, y], color=shade, linewidth=4, alpha=0.52, solid_capstyle="round"
            )
            axis.scatter(
                score, y, s=94, facecolor=shade, zorder=3, edgecolor="white", linewidth=1.2
            )
            axis.annotate(
                f"{score:.2f}",
                (score, y),
                xytext=(10, 0),
                bbox=dict(facecolor=axis.get_facecolor(), edgecolor="none", pad=0.5),
                textcoords="offset points",
                color=INK,
                fontsize=11.2,
                va="center",
                weight="bold",
            )
        axis.set_ylim(-0.65, len(METHODS) - 0.37)
        axis.tick_params(labelleft=not col)
        axis.set_xticks(np.arange(125, xmax + 1, 5))
    fig.text(
        0.055,
        0.094,
        "All swaps use 0133 and WiT renderings of the same code. Detail is the RGB residual after a five-tap blur. The border covers about 44% of the image.",
        color=SUBTLE,
        fontsize=10.6,
    )
    fig.text(
        0.055,
        0.055,
        "The dashed line marks each unmodified WiT. The swap requires the original 0133 decoder and serves as a diagnostic only.",
        color=SUBTLE,
        fontsize=10.6,
    )
    save(fig, "detail-transfer.png")


if __name__ == "__main__":
    comparison(audit())
