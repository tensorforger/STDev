from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=111,
        label="Ming isolate 1× DINO moments",
        source="ming",
        task="through",
        calls=1,
        trainer="standalone_v16",
        batch=2,
        steps=6400,
        crop=512,
        rate=0.00002,
        warmup=320,
        seed=18671,
        tests=(
            "ming:2",
            "ming:4",
            "ming:1",
        ),
        options={
            "modes": {"translate": 0.5, "single": 0.5},
            "scales": {"512": 0.1, "768": 0.15, "1024": 0.55, "rgba": 0.2},
            "translation_scales": {"512": 0.3, "768": 0.14, "1024": 0.36, "rgba": 0.2},
            "photo_ratio": 0.66,
            "translation_photos_512": 0.72,
            "token_ratio": 0.35,
            "translation_photos_1024": 0.72,
            "recompute_decode": False,
            "save_raw": False,
            "separate_moments": True,
        },
        parent=110,
    )
