from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=31,
        source="flux",
        label="Folded medium · readout",
        parent=None,
        architecture="bridge_v1",
        trainer="bridge_v1",
        network={"readout": "medium", "noise": 1.0},
        options={
            "mix": {"photos": 1.0},
            "tune": "readout",
            "alignment": 64,
            "critic": "features",
            "critic_rate": 2.5e-05,
            "adversarial": 0.01,
            "smoke_steps": 24,
        },
        effort="medium",
        batch=8,
        seed=12773,
        seconds=1500,
        rate=2e-05,
        warmup=160,
    )
