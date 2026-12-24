from interface import Experiment, Plan


class Run(Experiment):
    plan = Plan(number=0, source="h3", label="Conv 192", parent=None, network={"kind": "conv"})
