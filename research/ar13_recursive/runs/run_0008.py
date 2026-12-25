from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=8,
        label="Joint plus paired 1× reconstruction",
        source="flux2",
        task="joint",
        size=100,
        calls=1,
        parent=3,
        steps=3200,
        rate=0.00002,
        warmup=160,
        seed=18617,
        batch=1,
        crop=512,
        options={"aligned_prefix": True, "direct": 0.75},
        tests=(
            "flux2:2",
            "flux2:4",
            "flux2:1",
            "ay:2",
        ),
        trainer="dual_v3",
    )
