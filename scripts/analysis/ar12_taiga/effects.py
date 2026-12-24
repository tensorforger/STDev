"""Archive paired training contrasts that were tested in both latent spaces."""

import argparse
import json
import sys
from pathlib import Path

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factorial import evaluate

OUTPUT = RESEARCH_DIRECTORY / "ar12_taiga" / "effects.json"
STUDIES = {
    "early": [
        ([68, 70], ["Phase penalty on direct WiT"]),
        ([70, 72], ["DINOv2 moment weight 0.2 → 0.4"]),
        ([76, 78], ["Add a DINOv2 token critic to High"]),
        ([84, 86], ["Extra channels and a native skip in one call"]),
        ([88, 90], ["Double WiT width and depth"]),
    ],
    "14": [
        ([102, 104], ["Include a 64-pixel border during training"]),
        ([102, 106], ["Tune for two calls in place of four"]),
    ],
    "15m": [([102, 110], ["Increase token critic weight at 30 min"])],
    "15": [
        ([102, 108], ["Double the width of the High predictor"]),
        ([102, 110], ["Increase token critic weight at 60 min"]),
        ([106, 112], ["Replace the two-call readout with WiT"]),
    ],
    "16": [
        (
            [116, 118, 120, 122],
            ["Training crop 256 → 512", "Five sources vs photos", "Crop × source interaction"],
        ),
    ],
    "16b": [
        ([102, 124], ["Gradients through two calls at 30 min"]),
        ([102, 126], ["Longer DINOv2 moment averaging at 30 min"]),
    ],
    "16c": [
        ([130, 132], ["Narrow Low residual branches to 64 channels"]),
        ([130, 134], ["Narrow Low residual branches to 32 channels"]),
    ],
    "16d": [
        (
            [140, 120, 142, 144],
            [
                "DINOv2 moments on a new encoder",
                "Token critic on a new encoder",
                "Moments × critic interaction",
            ],
        ),
        ([144, 146], ["Rank corresponding real and predicted tokens"]),
    ],
    "16e": [
        ([148, 150], ["Native inputs to two-call WiT"]),
        ([150, 152], ["Retain 12 of 16 flow blocks"]),
        ([150, 154], ["Retain 8 of 16 flow blocks"]),
    ],
    "16f": [
        ([124, 156], ["74% photos in High with two gradient calls"]),
        ([126, 158], ["74% photos in High with longer moment averaging"]),
        ([128, 160], ["74% photos in one-call Medium"]),
        ([130, 162], ["74% photos in Low"]),
    ],
    "16h": [
        ([172, 174], ["Low 4× head with 32 input channels"]),
        ([172, 176], ["Low 4× head with 16 input channels"]),
    ],
    "16g": [
        ([102, 164], ["128-channel DINOv2 moments in High"]),
        ([102, 166], ["Train High with three aligned calls"]),
        ([128, 168], ["128-channel DINOv2 moments in one-call Medium"]),
        ([130, 170], ["128-channel DINOv2 moments in Low"]),
    ],
    "16i": [
        (
            [180, 182, 184, 186],
            ["4× phase weight in Low", "Per-image phase in Low", "Weight × per-image phase"],
        ),
    ],
    "17e": [([204, 206], ["Learn the transferred High base during RGB adaptation"])],
    "17d": [([200, 202], ["Frame correction for one-call Medium transfer"])],
    "17f": [
        (
            [208, 210, 212, 214],
            [
                "RGB rate 2e−5 instead of 6e−6 in High transfer",
                "30 additional minutes of velocity training in High transfer",
                "RGB rate × velocity stage",
            ],
        ),
    ],
    "17g": [
        ([98, 208], ["30 minutes of velocity vs 30 minutes of RGB at 6e−6"]),
        ([98, 210], ["30 minutes of velocity vs 30 minutes of RGB at 2e−5"]),
        ([98, 212], ["60 minutes of velocity vs switching to RGB at 6e−6 halfway"]),
        ([98, 214], ["60 minutes of velocity vs switching to RGB at 2e−5 halfway"]),
    ],
}


def archive(stages: list[str]) -> None:
    previous = json.loads(OUTPUT.read_text()) if OUTPUT.is_file() else {}
    for stage in stages:
        entries = []
        for numbers, labels in STUDIES[stage]:
            times = {"15m": [30, 30], "16b": [30, 0]}.get(stage)
            if stage == "16g" and numbers[0] == 102:
                times = [30, 0]
            if stage == "17g" and numbers[1] in (208, 210):
                times = [30, 0]
            report = evaluate(numbers, eager=numbers[0] == 76, minutes=times)
            if len(labels) != len(report["results"]):
                raise ValueError(numbers)
            entries.append(dict(labels=labels, **report))
        previous[stage] = entries
        print(stage, len(entries), "matched studies")
    pending = OUTPUT.with_suffix(".new")
    pending.write_text(
        json.dumps(
            {k: previous[k] for k in STUDIES if k in previous},
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
        )
        + "\n"
    )
    pending.replace(OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=tuple(STUDIES))
    archive(parser.parse_args().stages)
