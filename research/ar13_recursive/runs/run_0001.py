from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=1,
        label="Upscaler after fixed translation",
        source="flux2",
        task="upscaler",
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
            "flux2:2",
            "flux2:4",
            "ay:2",
        ),
    )
