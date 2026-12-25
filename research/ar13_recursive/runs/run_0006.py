from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=6,
        label="Translator through fixed upscaler",
        source="h3image",
        task="through",
        size=100,
        calls=1,
        parent=4,
        steps=3200,
        rate=0.00002,
        warmup=160,
        seed=18617,
        batch=1,
        crop=512,
        options={"aligned_prefix": True},
        tests=(
            "h3image:2",
            "h3image:4",
            "h3image:1",
        ),
    )
