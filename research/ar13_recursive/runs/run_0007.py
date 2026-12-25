from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=7,
        label="Joint through final 2x RGB",
        source="h3image",
        task="joint",
        size=100,
        calls=1,
        parent=5,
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
            "ay:2",
        ),
    )
