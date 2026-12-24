from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=4,
        source="h3",
        label="Window 256",
        parent=0,
        network={"kind": "window", "width": 256},
    )
