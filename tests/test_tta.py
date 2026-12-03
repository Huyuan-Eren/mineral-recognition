import torch

from training.tta import ensemble_probabilities, tta_probabilities


class DummyModel(torch.nn.Module):
    def forward(self, images):
        batch, _, height, width = images.shape
        logits = torch.zeros(batch, 2, height, width)
        logits[:, 1] = 5.0
        return logits


def test_tta_probabilities_are_normalized_and_confident():
    model = DummyModel().eval()
    probabilities = tta_probabilities(model, torch.randn(1, 3, 8, 8))
    assert probabilities.shape == (1, 2, 8, 8)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(1, 8, 8), atol=1e-5)
    assert float(probabilities[:, 1].min()) > 0.9


def test_ensemble_averages_probabilities():
    first = torch.tensor([[[[0.9]], [[0.1]]]])
    second = torch.tensor([[[[0.5]], [[0.5]]]])
    merged = ensemble_probabilities([first, second])
    assert torch.allclose(merged, torch.tensor([[[[0.7]], [[0.3]]]]))
