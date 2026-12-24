from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(
        number=6,
        source="h3",
        label="Preview 128",
        parent=0,
        network={"kind": "preview", "width": 128, "middle": 64, "fine": 32, "depth": 0},
        effort="low",
    )
