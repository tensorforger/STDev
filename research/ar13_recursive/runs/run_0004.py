from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=4,
        label="Standalone translator",
        source="h3image",
        task="translator",
        size=100,
        calls=1,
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
