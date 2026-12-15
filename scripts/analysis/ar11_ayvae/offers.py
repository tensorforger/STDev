"""Compare verified on-demand Vast.ai listings for an AyVAE run. No account or rental actions."""

import argparse
import json
from urllib.parse import urlencode
from urllib.request import urlopen


def offers(gpu: str, count: int, disk: int) -> list[dict]:
    """Request disk-inclusive hourly prices from the public search endpoint."""
    query = {
        "gpu_name": {"eq": gpu},
        "num_gpus": {"eq": count},
        "disk_space": {"gte": disk},
        "allocated_storage": disk,
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "type": "on-demand",
        "order": [["dph_total", "asc"]],
        "limit": 500,
        "disable_bundling": True,
    }
    url = "https://console.vast.ai/api/v0/bundles/?" + urlencode({"q": json.dumps(query)})
    with urlopen(url, timeout=20) as response:
        return json.load(response)["offers"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="RTX 5090")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--disk", type=int, default=1600)
    parser.add_argument("--hours", type=float, default=54)
    parser.add_argument("--down", type=float, default=3, help="TiB downloaded")
    parser.add_argument("--up", type=float, default=1, help="TiB uploaded")
    parser.add_argument("--reliability", type=float, default=0.98)
    parser.add_argument("--mbps", type=float, default=500)
    args = parser.parse_args()
    rows = []
    for offer in offers(args.gpu, args.count, args.disk):
        if (
            offer["reliability"] < args.reliability
            or offer["inet_down"] < args.mbps
            or offer["cuda_max_good"] < 13
            or offer["duration"] < args.hours * 3600
            or offer["disk_space"] < args.disk
            or offer["gpu_name"] != args.gpu
            or offer["num_gpus"] != args.count
            or offer["is_bid"]
            or offer["rented"]
            or not offer["rentable"]
            or offer["verification"] != "verified"
        ):
            continue
        total = (
            args.hours * offer["dph_total"]
            + args.down * offer["internet_down_cost_per_tb"]
            + args.up * offer["internet_up_cost_per_tb"]
        )
        rows.append((total, offer))
    print(
        "USD   $/hour   offer   machine    W   MiB  PCIe GB/s   Mbps   $/TB in/out   reliability   location"
    )
    for total, item in sorted(rows, key=lambda row: row[0]):
        print(
            f"{total:5.1f} {item['dph_total']:6.3f} {item['id']:9} {item['machine_id']:8} "
            f"{item['gpu_max_power']:4.0f} {item['gpu_ram']:5.0f} {item['pcie_bw']:8.1f} "
            f"{item['inet_down']:9.0f} {item['internet_down_cost_per_tb']:6.2f}/{item['internet_up_cost_per_tb']:<6.2f} "
            f"{item['reliability']:9.2%}   {item['geolocation']}"
        )


if __name__ == "__main__":
    main()
