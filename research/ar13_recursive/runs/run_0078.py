from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=78,
        label="H3 propagate through 4 calls",
        source="h3image",
        size=100,
        task="through",
        calls=4,
        parent=31,
        trainer="consistency_v12",
        batch=2,
        steps=5600,
        crop=512,
        rate=0.00002,
        warmup=280,
        seed=19051,
        tests=(
            "h3image:2",
            "h3image:4",
            "h3image:1",
            "h3image:2:mild",
            "h3image:2:noisy",
        ),
        options={
            "modes": {"translate": 0.5, "single": 0.5},
            "scales": {"512": 0.12, "768": 0.14, "1024": 0.74},
            "photo_ratio": 0.75,
            "translation_photos_1024": 0.75,
            "translation_photos_512": 0.4,
            "token_ratio": 0.35,
            "recompute_decode": True,
            "save_raw": False,
            "gradient_calls": 4,
            "checkpointed_translation": 12,
        },
    )
