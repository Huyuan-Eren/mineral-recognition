import copy

import torch
from torch import nn


def ema_warning(decay: float, steps: int, limit: float = 0.01) -> str | None:
    residual = decay**steps
    if residual <= limit:
        return None
    return (
        f"WARNING: ema_decay={decay} keeps {residual:.1%} of the initial weights "
        f"after {steps} steps; lower the decay or train longer"
    )


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(model)
        self.module.eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        source = model.state_dict()
        for name, shadow in self.module.state_dict().items():
            value = source[name]
            if shadow.dtype.is_floating_point:
                shadow.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                shadow.copy_(value)
