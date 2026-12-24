"""Build a standalone component study and attach it to an already rendered AR12 viewer."""

import argparse
import html
import json
import sys
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ar12_taiga"))
from viewer import validate_document, write

NAME = "q013_taiga_components"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / NAME
MAIN = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "taiga.html"
ARCHIVE = RESEARCH_DIRECTORY / "questions" / NAME / "results.json"
START = "<!-- Q013 BEGIN -->"
END = "<!-- Q013 END -->"
ANCHOR = '<section id="frontiers" class="section">'


def available() -> dict:
    """Use only complete pairs. A research archive also works on a machine without results."""
    if ARCHIVE.is_file():
        return json.loads(ARCHIVE.read_text())["measurements"]
    groups = {}
    for dataset in ("axis", "holdout"):
        for suffix in ("", "_primary"):
            paths = {key: OUTPUT / f"{key}_{dataset}{suffix}.json" for key in ("h3", "flux")}
            if all(path.is_file() for path in paths.values()):
                groups[dataset] = {key: json.loads(path.read_text()) for key, path in paths.items()}
                break
    return groups


def panel(groups: dict, finding: str, expanded: bool) -> str:
    """Embed only the measurements needed to switch views offline."""
    measurements = {
        dataset: {
            key: {field: source[field] for field in ("scores", "comparisons")}
            for key, source in sources.items()
        }
        for dataset, sources in groups.items()
    }
    status = (
        "Axis and reserved photos"
        if "holdout" in groups
        else "Axis v1 1k"
        if "axis" in groups
        else "Matched comparison in progress"
    )
    if not finding and groups:
        h3, flux = [groups["axis"][key]["scores"] for key in ("h3", "flux")]
        finding = (
            f"Training both parts changes patch FID from {h3['original']['patch_fid']:.4f} "
            f"to {h3['joint']['patch_fid']:.4f} on H3 and from {flux['original']['patch_fid']:.4f} "
            f"to {flux['joint']['patch_fid']:.4f} on FLUX.2."
        )
    if not finding:
        finding = (
            "We are comparing translator-only, decoder-only and joint training on both encoders. "
            "Two additional runs test a higher learning rate for the translator. "
            "The measurements will appear here after replaying all 1,000 Axis photos."
        )
    template = Path(__file__).with_name("viewer.html").read_text()
    data = json.dumps(measurements, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (
        template.replace("__OPEN__", "open" if expanded else "")
        .replace("__STATUS__", status)
        .replace("__FINDING__", html.escape(finding))
        .replace("__RESULTS__", data)
    )


def attach(document: str, section: str) -> str:
    """Preserve every byte of the original report outside this optional section."""
    if START in document:
        beginning, tail = document.split(START)
        _, ending = tail.split(END)
        document = beginning + ending
    if document.count(ANCHOR) != 1:
        raise ValueError("Expected the AR12 frontiers section")
    result = document.replace(ANCHOR, START + section + END + ANCHOR)
    validate_document(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--finding", default="")
    args = parser.parse_args()
    groups = available()
    finding = args.finding
    if not finding and ARCHIVE.is_file():
        finding = json.loads(ARCHIVE.read_text())["finding"]
    header = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Taiga · Translator and decoder training</title>
<style>body{background:#f3f6f4;color:#173932;font:15px/1.4 system-ui,sans-serif;margin:0}
main{margin:0 auto;max-width:1120px;padding:clamp(10px,3vw,36px)}
header{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-bottom:14px}
h1{font-weight:670;font-size:clamp(22px,3vw,29px);letter-spacing:-.8px;margin:0}
header span{font-size:13px;color:#506865}</style></head>
<body><main><header><h1>Taiga · Component study</h1>
<span>24 December 2026 · AR12 follow-up</span></header>"""
    standalone = header + panel(groups, finding, True) + "</main></body></html>\n"
    validate_document(standalone)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write(OUTPUT / "taiga_components.html", standalone)
    if args.attach:
        write(MAIN, attach(MAIN.read_text(), panel(groups, finding, False)))


if __name__ == "__main__":
    main()
