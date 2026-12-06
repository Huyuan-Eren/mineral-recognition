import torch
import torch.nn.functional as F


def focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    log_probabilities = F.log_softmax(logits, dim=1)
    log_pt = log_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
    loss = -((1.0 - log_pt.exp()) ** gamma) * log_pt
    if weight is None:
        return loss.mean()
    sample_weight = weight[targets]
    return (loss * sample_weight).sum() / sample_weight.sum()
