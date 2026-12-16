"""Axis v1 1k canonical zero-based indices, inspection targets and centers at 1024 pixels."""

from pathlib import Path

from stdev.pipelines.ayvae.pretrain.config import AXIS, read_json, write_json
from stdev.training.run_paths import RunPaths

FOCUS = {
    35: ("feather_barbs", 500, 420),
    80: ("leopard_whiskers", 335, 680),
    90: ("monkey_fur", 300, 390),
    120: ("balcony_rails", 492, 340),
    141: ("carved_letters", 155, 192),
    165: ("branches_blinds", 580, 496),
    183: ("ceiling_relief", 520, 673),
    206: ("garden_sign", 383, 295),
    248: ("insect_hairs", 561, 608),
    297: ("shop_names", 412, 590),
    298: ("small_storefront_text", 225, 498),
    325: ("distant_face", 525, 484),
    327: ("group_faces", 509, 303),
    343: ("eyes_in_shadow", 655, 652),
    354: ("portrait_fabric", 482, 335),
    370: ("beard_sunglasses", 486, 252),
    400: ("leaf_veins", 528, 411),
    438: ("sand_ripples", 420, 475),
    480: ("water_drops", 438, 370),
    530: ("tree_bark", 627, 540),
    591: ("alley_signs", 768, 308),
    675: ("neon_portrait", 538, 229),
    682: ("awning_text", 584, 166),
    737: ("street_reflections", 427, 469),
    750: ("component_labels", 386, 465),
    778: ("chip_text", 536, 584),
    843: ("board_markings", 382, 615),
    852: ("rear_plate", 418, 707),
    883: ("spokes_and_plate", 323, 500),
    900: ("paint_and_raindrops", 603, 585),
}


def selection(paths: RunPaths) -> list[dict]:
    names = read_json(AXIS / "manifest.json")
    selected = []
    for index, (detail, x, y) in FOCUS.items():
        source = Path(names["source_paths"][index])
        name = names["sample_names"][index]
        if name != f"{index:04d}" or not 128 <= x <= 896 or not 128 <= y <= 896:
            raise ValueError("Unexpected Axis crop index or inspection center")
        selected.append(
            dict(
                index=index,
                name=name,
                source=str(source),
                category=source.parent.name,
                detail=detail,
                x=x,
                y=y,
            )
        )
    assert len(selected) == 30 and len({r["category"] for r in selected}) == 8
    write_json(
        paths.benchmarks / "selection.json",
        dict(
            dataset=AXIS.name,
            panel_order=["bicubic_input", "prediction", "ground_truth"],
            crop_size=256,
            images=selected,
        ),
    )
    return selected
