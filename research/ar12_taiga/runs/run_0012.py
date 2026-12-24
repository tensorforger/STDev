from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=12,
        source="h3",
        label="VGG critics",
        initial=4,
        checkpoint="model",
        architecture="pyramid_v1",
        network={"kind": "window", "width": 256},
        gram=0.6,
        effort="medium",
        perceptual=0.25,
        parent=8,
        seconds=1200,
        rate=0.0001,
        warmup=160,
        options={"critic": "features", "adversarial": 0.01, "critic_rate": 2.5e-05},
        trainer="reconstruction_v2",
        seed=23191,
    )
