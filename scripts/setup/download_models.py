"""
Downloads third-party weights of the registry (`stdev.weights`) into `models/`. Reads HF_TOKEN from `.env` (gated
repos: FLUX.2, SD 3.5 need accepted licenses on the account).

Usage: python scripts/setup/download_models.py --list
       python scripts/setup/download_models.py --group flux2 [--group h3]
       python scripts/setup/download_models.py --name flux2_vae taef2
"""

import argparse
import os
import sys
import urllib.request

from huggingface_hub import snapshot_download

from stdev.storage.environment import load_env_file
from stdev.weights import GROUPS, WEIGHTS, WEIGHTS_BY_NAME, WeightSource, weights_of_group


def download(weight: WeightSource) -> None:
    if weight.url:
        destination = weight.local_directory / weight.check_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(weight.url, destination)
        return
    snapshot_download(
        weight.repo_id,
        revision=weight.revision,
        allow_patterns=list(weight.include) or None,
        local_dir=weight.local_directory,
        token=os.environ.get("HF_TOKEN"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", default=[], choices=GROUPS)
    parser.add_argument("--name", nargs="+", default=[], choices=sorted(WEIGHTS_BY_NAME))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--force", action="store_true", help="download even if the check file exists")
    arguments = parser.parse_args()

    if arguments.list or not (arguments.group or arguments.name):
        for weight in WEIGHTS:
            status = "present" if weight.is_present else "missing"
            source = weight.url or weight.repo_id
            print(f"{weight.name:22s} {status:8s} {','.join(weight.groups):32s} {source}")
        return

    load_env_file()
    selected = [weight for group in arguments.group for weight in weights_of_group(group)]
    selected += [WEIGHTS_BY_NAME[name] for name in arguments.name]
    failures = []
    for weight in dict.fromkeys(selected):
        if weight.is_present and not arguments.force:
            print(f"{weight.name}: present", flush=True)
            continue
        print(f"{weight.name}: downloading {weight.url or weight.repo_id}", flush=True)
        try:
            download(weight)
        except Exception as error:
            failures.append(weight.name)
            print(f"{weight.name}: FAILED ({error})", file=sys.stderr, flush=True)
    if failures:
        sys.exit(f"Failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
