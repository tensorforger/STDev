from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        label="Two live translators",
        parent=70,
        source="h3image",
        task="joint",
        size=100,
        calls=1,
        batch=1,
        crop=512,
        translator=29,
        upscaler=70,
        rate=0.00001,
        seed=27089,
        steps=4800,
        warmup=240,
        trainer="coupled_v11",
        number=80,
        options={
            "photo_ratio": 0.74,
            "translation_photos_512": 0.55,
            "translation_photos_1024": 0.74,
            "modes": {"translate": 0.4, "single": 0.4, "recursive": 0.2},
            "scales": {"512": 0.12, "768": 0.18, "1024": 0.7},
            "token_ratio": 0.35,
            "recompute_decode": True,
            "save_raw": False,
            "peer": {
                "photo_ratio": 0.74,
                "translation_photos_512": 0.55,
                "translation_photos_1024": 0.74,
                "source": "flux2",
                "calls": 1,
                "run": 25,
                "tasks": {"translate": "single", "single": "translate", "recursive": "recursive"},
            },
        },
        tests=(
            "h3image:2",
            "h3image:4",
            "h3image:1",
            "ay:2",
            "ay:4",
        ),
    )
