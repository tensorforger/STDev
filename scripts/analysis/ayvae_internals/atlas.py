"""Build the offline attention, residual and feature explorer from measured data."""

import argparse
import base64
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from stdev.pipelines.ayvae.pretrain.config import AXIS
from stdev.pipelines.ayvae.pretrain.selection import FOCUS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import component
from summarize import PRIMARY, ROOT, load

DEMO = [298, 120, 438, 530, 354, 35, 778, 883]
HEAD_COLUMNS = (
    "name",
    "delta",
    "low",
    "high",
    "sim_low",
    "sim_high",
    "win_rate",
    "token_delta",
    "token_sim_low",
    "token_sim_high",
    "first_delta",
    "second_delta",
    "raw_delta",
    "mean_delta",
    "mean_low",
    "mean_high",
    "change_rms",
    "entropy",
    "effective_keys",
    "map_signal",
    "map_feature",
    "map_descriptor",
    "map_discovery",
    "map_r",
    "map_shifted",
    "map_low",
    "map_high",
    "map_confirmed",
    "same_phase",
    "same_adjacent",
    "same_distant",
    "other_slots",
    "axis_same_phase",
    "h01_same_phase",
    "h12_same_phase",
    "sink",
    "self",
    "rank",
    "output_cka",
    "output_cka_with",
    "attention_cosine",
    "attention_cosine_with",
    "projected_rms",
    "top",
    "query_js",
    "window_js",
    "distance",
    "h01_entropy",
    "h12_entropy",
    "h20_raw_entropy",
    "axis_entropy",
    "rgb_delta",
    "alpha_delta",
    "projected_cosine",
    "within_window_fraction",
    "edge_entropy",
    "hard_fraction",
    "min_change_rms",
)


def encode(data: np.ndarray) -> str:
    return base64.b64encode(data.tobytes()).decode("ascii")


def normalized(values: np.ndarray) -> str:
    """Scale one spatial display to its own interior 3rd and 97th percentiles."""
    low, high = np.quantile(values[1:-1, 1:-1], [0.03, 0.97])
    return encode(
        np.clip(np.round((values - low) * 255 / max(high - low, 1e-8)), 0, 255).astype(np.uint8)
    )


def packed(probability: np.ndarray) -> str:
    """Compress rare attention weights with a cube root for the exploratory 8 by 8 display."""
    return encode(np.rint(255 * np.cbrt(probability.astype(np.float32))).astype(np.uint8))


def jpeg(rgb: np.ndarray, quality: int = 90) -> str:
    success, buffer = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise OSError("Encoding failed")
    return "data:image/jpeg;base64," + encode(buffer)


def image(index: int, high: bool = False) -> np.ndarray:
    folder = "ground_truth" if high else "low_resolution"
    value = cv2.imread(str(AXIS / folder / f"{index:04d}.png"))
    if value is None:
        raise FileNotFoundError(index)
    return cv2.cvtColor(value, cv2.COLOR_BGR2RGB)


def label(index: int) -> str:
    return f"{index:04d} · " + FOCUS[index][0].replace("_", " ").capitalize()


def read(table: Path) -> list[dict]:
    if not table.exists():
        return []

    def convert(text: str) -> float | str | None:
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return text

    with table.open() as f:
        return [{key: convert(text) for key, text in row.items()} for row in csv.DictReader(f)]


def neighborhoods() -> dict:
    maps = {
        "mean": dict(
            label="Mean over mixed validation",
            data=packed(np.load(PRIMARY / "attention_main.npz")["maps"]),
        )
    }
    if (PRIMARY / "examples.npz").exists():
        examples = np.load(PRIMARY / "examples.npz")
        for idx, coordinates, values in zip(
            examples["indices"][:3], examples["origins"][:3], examples["maps"][:3], strict=True
        ):
            pixels = image(idx)
            patches = []
            for x, y in coordinates[:2] // 2:
                patches.append(jpeg(pixels[y : y + 32, x : x + 32], 97))
            maps[str(idx)] = dict(label=label(idx), data=packed(values), patches=patches)
    return maps


def photo_panels(directory: Path) -> list[dict]:
    panels = []
    if not (directory / "panel.npz").exists():
        return panels
    with np.load(directory / "panel.npz") as data:
        maps = data["maps"].astype(np.float32)
        fields = data["fields"]
        indices = data["indices"]
    pooled = maps.reshape(len(maps), 4, 32, 4, 32, 4, -1).mean((3, 5))
    for n, idx in enumerate(indices):
        panels.append(
            dict(
                id=int(idx),
                label=label(idx),
                photo=jpeg(image(idx), 87),
                fields=[normalized(field) for field in fields[n].transpose(2, 0, 1)],
                activity=[
                    [normalized(field) for field in call.transpose(2, 0, 1)] for call in pooled[n]
                ],
            )
        )
    return panels


def textures(directory: Path) -> dict:
    if not (directory / "tuning.npz").exists():
        return {}
    tuning = np.load(directory / "tuning.npz")
    return dict(
        angles=tuning["angles"].tolist(),
        periods=tuning["periods"].tolist(),
        responses=tuning["activity"].mean(2).transpose(2, 0, 1).round(6).tolist(),
    )


def decoded_panels() -> list[dict]:
    panels = []
    for path in sorted((PRIMARY / "rollout").glob("batch_*.npz")):
        with np.load(path) as raw:
            selected = set(raw["indices"]) & set(DEMO)
            if not selected:
                continue
            crops = raw["crops"]
            for pos, idx in enumerate(raw["indices"]):
                if idx not in selected:
                    continue
                _, x, y = FOCUS[idx]
                truth = image(idx, True)[y - 128 : y + 128, x - 128 : x + 128]
                panels.append(
                    dict(
                        id=int(idx),
                        label=label(idx),
                        truth=jpeg(truth, 95),
                        crops={
                            name: jpeg(crop, 95)
                            for name, crop in zip(raw["names"], crops[pos], strict=True)
                            if "." not in name or "uniform/" in name
                        },
                    )
                )
    return sorted(panels, key=lambda item: DEMO.index(item["id"]))


def spatial(heads: list[dict]) -> dict:
    """One map per head and example with the same sign as the selected spatial descriptor."""
    path = PRIMARY / "head_features" / "examples.npz"
    if not path.exists():
        return {}
    data = np.load(path)
    maps = data["fields"]
    display = {}
    for i, idx in enumerate(data["indices"][:3]):
        items = []
        for j, head in enumerate(heads):
            layer, h = divmod(j, 18)
            values = maps[i, :, :, layer, h, int(head["map_signal"] == "output RMS")]
            items.append(normalized(np.sign(head["map_discovery"]) * values))
        display[str(idx)] = items
    return display


def patch_image(row: dict) -> np.ndarray:
    pixels = image(int(row["axis"]))
    x, y = int(row["x"]), int(row["y"])
    width = int(row["width"])
    return pixels[y : y + width, x : x + width]


def examples(tables: Path) -> dict:
    result = {}
    for row in read(tables / "patches.csv"):
        values = result.setdefault(row["name"], dict(low=[], high=[]))
        values[row["side"]].append(
            dict(
                axis=int(row["axis"]),
                x=int(row["x"]),
                y=int(row["y"]),
                activation=row["activation"],
                preview=jpeg(patch_image(row), 98),
            )
        )
    return result


def grid_maps(tables: Path) -> list[dict]:
    """Signed, spatially aligned error at each period, averaged over RGB for display."""
    path = ROOT / ("preview_grid.npz" if tables.name == "preview" else "grid.npz")
    if not path.exists():
        return []
    rows = read(tables / "grid.csv")
    with np.load(path) as data:
        assert [r["name"] for r in rows] == list(data["names"])
        for side in (4, 8, 16):
            maps = component(data["errors"], side).mean(0)
            for row, tile in zip(rows, maps, strict=True):
                prefix = f"period{side}"
                np.testing.assert_allclose(np.sqrt(np.mean(tile**2)), row[prefix + "_coherent"])
                row[prefix + "_tile"] = tile.mean(-1).round(5).ravel().tolist()
    return rows


def create(preview: bool = False) -> None:
    tables = ROOT / ("preview" if preview else "tables")
    heads = [{key: row.get(key) for key in HEAD_COLUMNS} for row in read(tables / "heads.csv")]
    features = PRIMARY / "features"
    blocks = read(tables / "blocks.csv")
    summary = load(tables / "summary.json")
    decoded = read(tables / "decoded.csv")
    body = dict(
        preview=preview,
        summary=summary,
        spatial=spatial(heads),
        phase=read(tables / "phase.csv"),
        offsets=read(tables / "offsets.csv"),
        relative=read(tables / "relative.csv"),
        factors=read(tables / "offset_components.csv"),
        opacity=read(tables / "opacity.csv"),
        masks=read(tables / "alpha_blocks.csv"),
        alpha=read(tables / "alpha_decode.csv"),
        alphaTest=read(tables / "alpha_test.csv"),
        alphaSpread=read(tables / "alpha_variance.csv"),
        grid=grid_maps(tables),
        branches=read(tables / "branches.csv"),
        late=read(tables / "late_edits.csv"),
        joint=read(tables / "joint.csv"),
        heads=heads,
        blocks=blocks,
        features=read(tables / "features.csv"),
        patches=examples(tables),
        attention=neighborhoods(),
        photos=photo_panels(features),
        tuning=textures(features),
        routing=read(tables / "routing.csv"),
        decoded=decoded,
        panels=decoded_panels(),
        metadata=load(PRIMARY / "snapshot.json"),
    )
    if not preview:
        assert (
            len(body["alphaTest"]) == 15 and len(body["branches"]) == 8 and len(body["grid"]) >= 47
        )
        assert len(body["relative"]) == 7
        assert len(body["offsets"]) == 22 and len(body["factors"]) == 7
        assert len(body["joint"]) in (0, 4) and len(body["masks"]) == 28 and len(body["late"]) == 9
        assert len(body["spatial"]) == 3 and len(body["patches"]) == 9 and len(body["alpha"]) == 8
        assert (
            len(body["panels"]) == 8
            and len(decoded) == 41
            and len(heads) == 432
            and len(blocks) == 26
        )
        assert (
            len(body["features"]) == 10
            and len(body["photos"]) == 30
            and len(body["attention"]) == 4
        )
    target = ROOT / ("preview.html" if preview else "Steppe-AyVAE-internals.html")
    template = Path(__file__).with_name("atlas.html").read_text()
    data = json.dumps(body, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    assert template.count("__DATA__") == 1
    target.write_text(template.replace("__DATA__", data))
    print(target.name, round(target.stat().st_size / 2**20, 1), "MiB")


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--preview", action="store_true")
    create(argument_parser.parse_args().preview)
