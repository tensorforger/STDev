"""
Credentials and settings from the repository `.env` file (see `docs/setup.md` for the keys).
"""

import os
from pathlib import Path

from stdev.paths import ENV_PATH

S3_VARIABLES = ("S3_ENDPOINT_URL", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY")


def load_env_file(path: Path = ENV_PATH) -> None:
    """
    Loads KEY=VALUE lines into the environment; variables that are already set win.
    """
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.removeprefix("export ").strip(), value.strip().strip("'\""))


def missing_variables(names: tuple[str, ...]) -> list[str]:
    """
    Names from `names` that are not set after loading the `.env` file.
    """
    load_env_file()
    return [name for name in names if not os.environ.get(name)]
