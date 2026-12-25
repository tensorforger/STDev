from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=15,
        label="Translator with a shared 1× and 2× loss",
        source="h3image",
        task="through",
        size=100,
        calls=1,
        parent=6,
        steps=3200,
        rate=0.00002,
        warmup=160,
        seed=18617,
        batch=1,
        crop=512,
        options={"aligned_prefix": True, "shared_copies": 2},
        tests=(
            "h3image:2",
            "h3image:4",
            "h3image:1",
        ),
        trainer="dual_v3",
    )
