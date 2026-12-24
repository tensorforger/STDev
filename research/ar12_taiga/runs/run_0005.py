from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=5,
        source="flux",
        label="Window 256",
        parent=1,
        network={"kind": "window", "width": 256},
    )
