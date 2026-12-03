import torch


def tta_probabilities(model, images: torch.Tensor) -> torch.Tensor:
    variants = [
        (images, lambda tensor: tensor),
        (torch.flip(images, dims=[3]), lambda tensor: torch.flip(tensor, dims=[3])),
        (torch.flip(images, dims=[2]), lambda tensor: torch.flip(tensor, dims=[2])),
        (
            torch.rot90(images, 1, dims=[2, 3]),
            lambda tensor: torch.rot90(tensor, -1, dims=[2, 3]),
        ),
    ]
    probabilities = []
    with torch.no_grad():
        for variant, inverse in variants:
            logits = model(variant)
            probabilities.append(torch.softmax(inverse(logits), dim=1))
    return torch.stack(probabilities, dim=0).mean(dim=0)


def ensemble_probabilities(probability_list: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(probability_list, dim=0).mean(dim=0)
