from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=2,
        source="h3",
        label="Conv 192 · Gram 2.4",
        parent=0,
        network={"kind": "conv"},
        gram=2.4,
    )
