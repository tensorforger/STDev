from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=10,
        label="Translator alternating 1× and 2×",
        source="flux2",
        task="through",
        size=100,
        calls=1,
        parent=2,
        steps=3200,
        rate=0.00002,
        warmup=160,
        seed=18617,
        batch=1,
        crop=512,
        options={"aligned_prefix": True, "modes": {"translate": 0.5, "single": 0.5}},
        tests=(
            "flux2:2",
            "flux2:4",
            "flux2:1",
        ),
        trainer="dual_v3",
    )
