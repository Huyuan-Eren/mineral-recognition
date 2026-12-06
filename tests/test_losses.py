import torch
import torch.nn.functional as F

from training.losses import focal_cross_entropy


def test_gamma_zero_equals_weighted_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(4, 3, 5, 5)
    targets = torch.randint(0, 3, (4, 5, 5))
    weight = torch.tensor([0.5, 1.0, 2.0])

    assert torch.allclose(
        focal_cross_entropy(logits, targets, weight=weight, gamma=0.0),
        F.cross_entropy(logits, targets, weight=weight),
        atol=1e-6,
    )


def test_focal_downweights_confident_correct_pixel():
    logits = torch.tensor([[[[10.0]], [[0.0]]], [[[0.0]], [[0.0]]]])
    targets = torch.tensor([[[0]], [[0]]])

    focal = focal_cross_entropy(logits, targets, gamma=2.0)
    plain = focal_cross_entropy(logits, targets, gamma=0.0)

    assert focal < plain


def test_focal_penalises_wrong_prediction_more_than_uncertain_one():
    wrong = torch.tensor([[[[10.0]], [[0.0]]]])
    uncertain = torch.tensor([[[[0.0]], [[0.0]]]])
    targets = torch.tensor([[[1]]])

    assert focal_cross_entropy(wrong, targets) > focal_cross_entropy(uncertain, targets)
