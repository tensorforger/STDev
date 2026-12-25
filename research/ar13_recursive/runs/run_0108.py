from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=108,
        label="Wan amplify 1× adversarial",
        source="wan21",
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
            "wan21:2",
            "wan21:4",
            "wan21:1",
        ),
        options={
            "modes": {"translate": 0.5, "single": 0.5},
            "scales": {"512": 0.12, "768": 0.2, "1024": 0.68},
            "translation_scales": {"512": 0.38, "768": 0.18, "1024": 0.44},
            "photo_ratio": 0.66,
            "translation_photos_512": 0.72,
            "token_ratio": 0.35,
            "translation_photos_1024": 0.72,
            "recompute_decode": False,
            "save_raw": False,
            "standalone_adversarial": 2.5,
        },
        parent=104,
    )
