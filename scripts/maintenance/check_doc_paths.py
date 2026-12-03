"""
Lists repository paths mentioned in tracked text files (`src/...`, `scripts/...`, `reports/...`, `research/...`,
`docs/...`, `notebooks/...`, `.agents/...`) that do not exist. Run after moving or renaming files; references in
`reports/legacy/` and in the "Old paths" table of `docs/storage.md` are expected to be missing.

Usage: python scripts/maintenance/check_doc_paths.py ["*.md" "*.py" ...]
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT_PREFIXES = ("src/", "scripts/", "reports/", "research/", "docs/", "notebooks/", ".agents/")
PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_./-])((?:" + "|".join(re.escape(prefix) for prefix in ROOT_PREFIXES) + r")[A-Za-z0-9_./*<>{}-]*)"
)
PLACEHOLDER_CHARACTERS = "*<>{}"


def normalize_candidate(match: str) -> str:
    candidate = match.rstrip(".,:;)")
    if any(character in candidate for character in PLACEHOLDER_CHARACTERS):
        candidate = re.split(r"[*<>{}]", candidate)[0].rsplit("/", 1)[0]
    return candidate.removesuffix("/")


def find_missing_paths(file_patterns: list[str]) -> dict[str, list[str]]:
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", *file_patterns], capture_output=True, text=True, check=True
    )
    missing: dict[str, list[str]] = {}
    for file_name in listed.stdout.split():
        path = Path(file_name)
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            for match in PATH_PATTERN.findall(line):
                candidate = normalize_candidate(match)
                if candidate and not Path(candidate).exists() and not Path(candidate + ".py").exists():
                    missing.setdefault(candidate, []).append(f"{file_name}:{line_number}")
    return missing


def main() -> None:
    missing = find_missing_paths(sys.argv[1:] or ["*.md"])
    for candidate, places in sorted(missing.items()):
        suffix = " ..." if len(places) > 3 else ""
        print(f"{candidate}  <- {', '.join(places[:3])}{suffix} ({len(places)})")
    print(f"{len(missing)} missing paths")


if __name__ == "__main__":
    main()
