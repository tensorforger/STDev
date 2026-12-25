"""Build a matched generated-image gallery and per-source summaries without a web service."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"


def main() -> None:
    rows = []
    groups = defaultdict(list)
    for file in sorted((FOLDER / "generated").glob("*/*/*/*/scores.json")):
        record = json.loads(file.read_text())
        info = record["identity"]
        scene = record["generation"]
        key = (info["source"], info["scale"], info["model"])
        if not all(
            (file.parent / f"{s}.png").is_file() for s in ("scene", "center", "detail", "flat")
        ):
            raise FileNotFoundError(file)
        groups[key].append(record)
        rows.append(
            dict(
                source=key[0],
                factor=key[1],
                model=key[2],
                name=info["name"],
                width=scene["width"],
                height=scene["height"],
                prompt=scene["prompt"],
                scores=record["scores"],
                files=file.parent.relative_to(FOLDER).as_posix(),
            )
        )
    summaries = []
    for (source, scale, model), items in groups.items():
        average = {}
        for metric in items[0]["scores"]:
            values = [x["scores"][metric] for x in items if x["scores"][metric] is not None]
            if values:
                average[metric] = statistics.mean(values)
        summaries.append(
            dict(
                source=source,
                factor=scale,
                model=model,
                average=average,
                count=len(items),
                peak_gib=max(x["peak_gib"] for x in items),
            )
        )
    result = json.dumps(rows, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    template = Path(__file__).with_name("generated.html").read_text()
    target = FOLDER / "generated.html"
    temporary = target.with_suffix(".pending")
    temporary.write_text(template.replace("__SCENES__", result.replace("<", "\\u003c")))
    temporary.replace(target)
    (FOLDER / "generated_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(target, len(rows), "renders", len(summaries), "groups")


if __name__ == "__main__":
    main()
