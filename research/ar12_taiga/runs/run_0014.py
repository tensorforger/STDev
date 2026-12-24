from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=14,
        source="h3",
        label="Wavelet + quantile",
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
        options={"band": 0.015, "quantile": 0.15},
        trainer="reconstruction_v2",
        seed=23191,
    )
