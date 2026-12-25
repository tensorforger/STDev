from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=12,
        label="Joint plus paired 1× reconstruction",
        source="h3image",
        task="joint",
        size=100,
        calls=1,
        parent=7,
        steps=3200,
        rate=0.00002,
        warmup=160,
        seed=18617,
        batch=1,
        crop=512,
        options={"aligned_prefix": True, "direct": 0.75},
        tests=(
            "h3image:2",
            "h3image:4",
            "h3image:1",
            "ay:2",
        ),
        trainer="dual_v3",
    )
