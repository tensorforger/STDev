"""Pin the strongest evaluated snapshot for use by subsequent stages."""

import argparse
import json

from stdev.pipelines.vae.pins import restore_selection, upload_selection
from stdev.pipelines.vae.selection import select


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--metric")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--upload", action="store_true")
    action.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if args.restore:
        record = restore_selection(args.run_name)
    else:
        record = select(args.run_name, args.metric)
        if args.upload:
            record = upload_selection(args.run_name)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
