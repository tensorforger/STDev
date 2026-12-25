from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=75,
        label="H3 clean Ay 500M guidance",
        source="h3image",
        size=100,
        task="through",
        calls=1,
        parent=29,
        trainer="guided_v13",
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
            "guide_size": 500,
            "guide_output": 0.06,
        },
    )
