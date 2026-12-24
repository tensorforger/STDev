from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=20,
        source="h3",
        label="Preview + windows",
        initial=6,
        checkpoint="model",
        architecture="lite_v1",
        network={"depth": 2, "block": "window"},
        gram=0.6,
        effort="low",
        perceptual=0.25,
        trainer="reconstruction_v2",
        parent=16,
        seed=12119,
        seconds=900,
        rate=0.00015,
        warmup=200,
        options={
            "alignment": 64,
            "critic": "features",
            "adversarial": 0.01,
            "critic_rate": 2.5e-05,
        },
    )
