from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=3,
        source="flux",
        label="Conv 192 · Gram 2.4",
        parent=1,
        network={"kind": "conv"},
        gram=2.4,
    )
