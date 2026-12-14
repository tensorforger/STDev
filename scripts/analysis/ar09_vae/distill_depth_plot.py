"""Show the paired 2, 4 and 6-block tests at equal wall time and at equal update counts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from distill_depth import DEPTHS, DEST, ROOT, UPDATES, stages
from distill_panels import ACCENT, HIGHLIGHT, INK, TEXT, label, page, save
from response_controls import read, write_json


def rows() -> dict:
    timing = read(ROOT / "timing" / "release.json")
    results = read(ROOT / "scores.json")
    measurements = {}
    photo_hashes = set()
    for name, blocks in DEPTHS.items():
        scores = results[name]
        entry = dict(name=name, blocks=blocks, parameters=scores["decoder_parameters"])
        tile = read(ROOT / "tiles" / (name + ".json"))
        assert timing["settings"]["weights"][name] == tile["weights"] and tile["grid"] == 8
        entry.update(ms=timing["sizes"]["1024x1024"][name]["mean"], margin=8 * tile["halo"])
        for stage, metadata in stages(name).items():
            data = read(DEST / f"{name}_{stage}.json")
            assert data["name"] == name and data["blocks"] == blocks
            photo_hashes.add(data["photo_codes"])
            assert all(data[k] == v for k, v in metadata.items())
            if stage == "model":
                assert metadata["checkpoint"] == tile["weights"]["weights"]
            entry["final" if stage == "model" else str(data["steps"])] = dict(
                steps=data["steps"],
                seconds=data["seconds"],
                lr=data.get("lr"),
                photo=data["photo"]["patch_fid"],
                steppe=data["steppe"]["patch_fid"],
                dit=data["dit"]["fid"],
            )
        measurements[name] = entry
    assert len(photo_hashes) == 1
    write_json(DEST / "summary.json", measurements)
    return measurements


def render(ledger: dict) -> None:
    image, draw = page(
        1740,
        1084,
        "What do two extra WiT blocks buy?",
        "Fixed width 384   /   Same 0133 encoder, latent modulation and upsampling   /   Same seed, loss and crop stream   /   Axis v1 1k and Imagenette",
    )
    values = list(ledger.values())
    label(draw, 38, 151, "After 30 minutes per decoder", 25, True)
    fields = (
        ("WiT blocks", 126),
        ("Run", 283),
        ("Weights", 444),
        ("Updates", 638),
        ("Decode", 815),
        ("Tile margin", 991),
        ("Photo ↓", 1193),
        ("Steppe 2× ↓", 1388),
        ("DiT ↓", 1593),
    )
    draw.rounded_rectangle((36, 185, 1702, 235), 9, fill="#DDE9F2")
    for title, x in fields:
        label(draw, x, 209, title, 21, True, INK, "mm")
    sources = ("photo", "steppe", "dit")
    for idx, entry in enumerate(values):
        y = 271 + 59 * idx
        if not idx % 2:
            draw.rectangle((36, y - 26, 1702, y + 26), fill="#EAF0F5")
        final = entry["final"]
        row = [
            str(entry["blocks"]),
            entry["name"],
            f"{entry['parameters'] / 1e6:.2f} M",
            f"{final['steps']:,}",
            f"{entry['ms']:.2f} ms",
            f"{entry['margin']} px",
            f"{final['photo']:.4f}",
            f"{final['steppe']:.4f}",
            f"{final['dit']:.2f}",
        ]
        for k, ((_, x), value) in enumerate(zip(fields, row, strict=True)):
            best = k >= 6 and final[sources[k - 6]] == min(
                v["final"][sources[k - 6]] for v in values
            )
            if best:
                draw.rounded_rectangle((x - 78, y - 23, x + 78, y + 23), 8, fill=HIGHLIGHT)
            label(draw, x, y, value, 22, k == 0 or best, ACCENT if best else INK, "mm")
    label(draw, 38, 464, "After the same number of updates", 25, True)
    label(
        draw,
        1702,
        464,
        "16 crops per step    ·    Lower is better in every panel",
        20,
        False,
        TEXT,
        "rm",
    )
    for column, (source, title) in enumerate(
        zip(sources, ("Photo patch FID", "Steppe 2× patch FID", "Imagenette DiT FID"), strict=True)
    ):
        start = 36 + 562 * column
        draw.rounded_rectangle((start, 505, start + 542, 796), 12, fill="#EAF0F5")
        label(draw, start + 20, 541, title, 22, True)
        label(draw, start + 20, 595, "Updates", 18, True, TEXT)
        for i, entry in enumerate(values):
            x = start + 205 + 129 * i
            label(draw, x, 595, f"{entry['blocks']} blocks", 18, True, TEXT, "mm")
            for j, count in enumerate(UPDATES):
                y = 647 + 54 * j
                if i == 0:
                    label(draw, start + 20, y, f"{count:,}", 20)
                key = str(count)
                value = entry[key][source]
                best = value == min(v[key][source] for v in values)
                if best:
                    draw.rounded_rectangle((x - 57, y - 21, x + 57, y + 21), 7, fill=HIGHLIGHT)
                label(
                    draw,
                    x,
                    y,
                    f"{value:.2f}" if source == "dit" else f"{value:.4f}",
                    20,
                    best,
                    ACCENT if best else INK,
                    "mm",
                )
    count = str(UPDATES[-1])
    minutes = "    /    ".join(
        f"{v['blocks']} blocks   {v[count]['seconds'] / 60:.2f} min" for v in values
    )
    rates = "   /   ".join(f"{v[count]['lr'] * 1e4:.2f}" for v in values)
    label(draw, 38, 839, f"Time to 11,512 updates     {minutes}", 20, True)
    notes = [
        f"Learning rates at 11,512 updates (×10⁻⁴), in block order    {rates}.    All three used 3 × 10⁻⁴ at 2,048 and 4,096 updates.",
        "Same 1,000 input images at 1024², same 30-step Steppe codes and 3,925 DiT codes at 128². Raw bf16 decoders, posterior means, no HFF.",
        "Decode time is batch one on one RTX 5090 at 1024². Margins apply to a 256² tile on the 64-pixel grid. Green marks the lowest value in each test.",
        "One initialization per depth. The six-block model starts with two identity residual blocks. The two-block model retains the first pair.",
    ]
    for index, line in enumerate(notes):
        label(draw, 38, 893 + 46 * index, line, 19, False, TEXT)
    save(image, "depth-384")


if __name__ == "__main__":
    render(rows())
