from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=9,
        source="flux",
        label="Continue",
        initial=5,
        checkpoint="model",
        architecture="pyramid_v1",
        network={"kind": "window", "width": 256},
        gram=0.6,
        effort="medium",
        perceptual=0.25,
        parent=5,
        seconds=1200,
        rate=0.0001,
        warmup=160,
        options={},
        trainer="reconstruction_v2",
        seed=23191,
    )
