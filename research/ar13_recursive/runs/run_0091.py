from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=91,
        label="H3 paired clean consistency",
        source="h3image",
        size=100,
        task="through",
        calls=1,
        parent=90,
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
            "h3image:2:jpeg",
            "h3image:2:relay",
        ),
        options={
            "modes": {"translate": 0.5, "single": 0.5},
            "scales": {"512": 0.12, "768": 0.14, "1024": 0.74},
            "photo_ratio": 0.75,
            "translation_photos_1024": 0.75,
            "translation_photos_512": 0.4,
            "token_ratio": 0.35,
            "single_options": {
                "sources": {
                    "h3image": 0.64,
                    "cycled_h3image": 0.12,
                    "relay_h3image": 0.12,
                    "drift_h3image": 0.12,
                },
                "photo_sources": {"h3image": 1},
            },
            "recompute_decode": True,
            "save_raw": False,
            "consistency": 0.08,
        },
    )
