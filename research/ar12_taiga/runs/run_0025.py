from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=25,
        source="flux",
        label="Code modulation",
        parent=23,
        architecture="conditioned_v1",
        network={"condition": True},
        trainer="jitter_v1",
        options={
            "mix": {"photos": 1.0},
            "alignment": 64,
            "critic": "features",
            "adversarial": 0.01,
            "critic_rate": 2.5e-05,
            "transfer": False,
            "jitter": 0,
        },
        seconds=1800,
        rate=0.0002,
        warmup=400,
        seed=12931,
    )
