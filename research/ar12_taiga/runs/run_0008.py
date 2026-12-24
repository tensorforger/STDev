from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=8,
        source="h3",
        label="Continue",
        initial=4,
        checkpoint="model",
        architecture="pyramid_v1",
        network={"kind": "window", "width": 256},
        gram=0.6,
        effort="medium",
        perceptual=0.25,
        parent=4,
        seconds=1200,
        rate=0.0001,
        warmup=160,
        options={},
        trainer="reconstruction_v2",
        seed=23191,
    )
