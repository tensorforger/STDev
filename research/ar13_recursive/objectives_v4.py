"""Combine the AR12 token critic with optional local frequency matching on Steppe chains."""

import torch
from data_v1 import Mixture
from dual_v3 import Both
from interface import Plan
from recursion_v2 import Inputs, Recursive
from texture_v1 import energy
from token_v1 import TokenLoss, token_critic
from torch import Tensor, nn
from training_v1 import Update, run


class LocalEnergy(nn.Module):
    """A log-energy target on aligned 16×16 regions with a floor to suppress low-amplitude noise."""

    def __init__(self, previous: nn.Module, strength: float) -> None:
        super().__init__()
        self.previous = previous
        self.strength = strength

    def forward(self, prediction: Tensor, reference: Tensor) -> tuple[Tensor, ...]:
        """Paired signed RGB [B,3,H,W] crops to VGG, two GAN terms, moments and cosine losses."""
        feature, generator, hinge, moments, cosine = self.previous(prediction, reference)
        with torch.autocast("cuda", enabled=False):
            difference = (energy(prediction.float()) - energy(reference.float())).abs().mean()
        return feature + self.strength * difference, generator, hinge, moments, cosine


def augment(trainer: Update) -> None:
    """Attach the training-only heads before graph capture. Leave all inference networks unchanged."""
    ratio = trainer.options.get("token_ratio", 0.0)
    if ratio:
        extra = token_critic().to(device="cuda", memory_format=torch.channels_last)
        trainer.challenger.add_param_group({"params": extra.parameters()})
        trainer.modules.append(extra)
        trainer.critic = nn.ModuleList((trainer.critic, extra))
        trainer.objective.original = TokenLoss(trainer.distribution, extra, ratio)
    strength = trainer.options.get("energy", 0.0)
    if strength:
        trainer.objective.original = LocalEnergy(
            trainer.objective.original, strength / trainer.options["perceptual"]
        )


class UpscalerObjective(Recursive):
    """Evaluate feedback from previous steps using a stronger perceptual loss."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        augment(self)


class TranslatorObjective(Update):
    """Keep all gradients on the standalone translator."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        augment(self)


class ChainObjective(Both):
    """Supervise the intermediate and final images through a shared set of feature critics."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        augment(self)


def train(plan: Plan, smoke: bool) -> None:
    implementation = {
        "translator": TranslatorObjective,
        "upscaler": UpscalerObjective,
        "joint": ChainObjective,
        "through": ChainObjective,
    }[plan.task]
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, implementation, Mixture if plan.task == "translator" else Inputs)
