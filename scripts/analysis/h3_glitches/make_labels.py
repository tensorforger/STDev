"""Labelled glitch spots (visually confirmed, full image H3 token coordinates): dev, held-out and clean 1024 controls."""

import json

GLITCH = "/home/user/comfyui/output/h3_glitch/"
USER = "/home/user/comfyui/output/h3_user/"
FAILURE = "/home/user/comfyui/output/h3_failure/"

DEV = [
    (USER + "u261", "lip", 49, 59),
    (USER + "u261", "watch", 96, 47),
    (GLITCH + "long_1664x2496_s11", "shoulder", 80, 67),
    (GLITCH + "long_1664x2496_s11", "hair_purple", 33, 66),
    (FAILURE + "fashion_1664x2496_s101", "jeans_teal", 104, 55),
    (FAILURE + "fashion_1664x2496_s101", "chin_line", 56, 56),
]
HELDOUT = [
    (USER + "u261", "ring", 86, 35),
    (GLITCH + "long_1664x2496_s33", "wall_green", 11, 11),
    (FAILURE + "fashion_2048x2048_s202", "hair_green", 22, 55),
    (FAILURE + "fashion_2048x2048_s202", "hair_sheen", 31, 82),
    (FAILURE + "portrait_man_2048x2048_s202", "hair_pink", 12, 78),
    (GLITCH + "long_1664x2496_s22", "bag_purple", 80, 23),
]
CONTROL = [
    (FAILURE + f"{name}_1024x1024_s404", f"control_{name}", 32, 32)
    for name in ("portrait_man", "beauty", "interior", "street", "fashion")
]


def to_labels(entries: list, glitch: bool) -> list:
    return [
        {"latent": f"{prefix}_00001_.latent", "name": name, "row": row, "column": column, "glitch": glitch}
        for prefix, name, row, column in entries
    ]


if __name__ == "__main__":
    for split, entries, glitch in (("dev", DEV, True), ("heldout", HELDOUT, True), ("control", CONTROL, False)):
        with open(f"labels_{split}.json", "w") as file:
            json.dump(to_labels(entries, glitch), file, indent=1)
