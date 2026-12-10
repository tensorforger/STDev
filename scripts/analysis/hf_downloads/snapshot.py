"""
Appends one snapshot of the Hugging Face download and like counters of all TensorForger models and spaces to
`reports/strategy/hf_downloads.csv`. The Hub has no public daily download history, so trends come from these snapshots.

Counters: `downloads` is a rolling 30-day window, `downloads_all_time` is cumulative (use it for trends). For the Steppe
repositories a download is one `config.json` request, i.e. one model load by the node pack, not one user.

Standard library only (runs from a systemd user timer with the system Python):
    python3 -I scripts/analysis/hf_downloads/snapshot.py
"""

import argparse
import csv
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

AUTHOR = "TensorForger"
API_ROOT = "https://huggingface.co/api"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[3] / "reports" / "strategy" / "hf_downloads.csv"
COLUMNS = ["timestamp_utc", "kind", "repository", "downloads", "downloads_all_time", "likes", "created_at"]
ATTEMPTS = 5
RETRY_SECONDS = 60


def fetch_json(url: str) -> list[dict]:
    request = urllib.request.Request(url, headers={"User-Agent": "hf-download-snapshot"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_repositories(kind: str) -> list[dict]:
    """
    returns:
        one entry per repository of AUTHOR: {"id", "downloads", "downloadsAllTime", "likes", "createdAt"}
        (spaces have no download counters)
    """
    fields = ["likes", "createdAt"] + (["downloads", "downloadsAllTime"] if kind == "model" else [])
    query = "&".join(f"expand[]={field}" for field in fields)
    return fetch_json(f"{API_ROOT}/{kind}s?author={AUTHOR}&limit=1000&{query}")


def fetch_snapshot() -> list[dict]:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for kind in ("model", "space"):
        for repository in sorted(fetch_repositories(kind), key=lambda entry: entry["id"]):
            rows.append(
                {
                    "timestamp_utc": timestamp,
                    "kind": kind,
                    "repository": repository["id"],
                    "downloads": repository.get("downloads", ""),
                    "downloads_all_time": repository.get("downloadsAllTime", ""),
                    "likes": repository.get("likes", ""),
                    "created_at": repository.get("createdAt", ""),
                }
            )
    return rows


def append_rows(output: Path, rows: list[dict]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists() or output.stat().st_size == 0
    with output.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()

    for attempt in range(1, ATTEMPTS + 1):
        try:
            rows = fetch_snapshot()
            break
        except OSError as error:
            print(f"attempt {attempt}/{ATTEMPTS} failed: {error}", file=sys.stderr)
            if attempt == ATTEMPTS:
                return 1
            time.sleep(RETRY_SECONDS)
    append_rows(arguments.output, rows)
    print(f"{len(rows)} rows -> {arguments.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
