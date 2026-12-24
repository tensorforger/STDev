from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=29,
        source="flux",
        label="Ay + shared shifts",
        parent=27,
        architecture="conditioned_v1",
        network={"condition": True},
        trainer="jitter_v1",
        options={
            "mix": {"photos": 1.0},
            "alignment": 64,
            "critic": "features",
            "adversarial": 0.01,
            "critic_rate": 2.5e-05,
            "transfer": True,
            "jitter": 16,
        },
        seconds=1800,
        rate=0.0002,
        warmup=400,
        seed=12931,
    )
