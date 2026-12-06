import pytest
import torch
from torch import nn

from training.ema import ModelEMA, ema_warning


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        return self.bn(self.conv(x))


def test_update_interpolates_parameters():
    model = Tiny()
    with torch.no_grad():
        model.conv.weight.fill_(1.0)
    ema = ModelEMA(model, decay=0.5)
    with torch.no_grad():
        model.conv.weight.fill_(0.0)

    ema.update(model)

    assert ema.module.conv.weight.item() == pytest.approx(0.5)


def test_update_copies_integer_buffers():
    model = Tiny()
    ema = ModelEMA(model, decay=0.5)
    model(torch.ones(1, 1, 2, 2))

    ema.update(model)

    assert int(ema.module.bn.num_batches_tracked) == int(model.bn.num_batches_tracked)


def test_ema_parameters_do_not_require_grad():
    model = Tiny()
    ema = ModelEMA(model)

    assert all(not parameter.requires_grad for parameter in ema.module.parameters())


def test_state_dict_keys_match_source_model():
    model = Tiny()
    ema = ModelEMA(model)

    assert set(ema.module.state_dict()) == set(model.state_dict())


def test_warning_reports_residual_initial_weight():
    warning = ema_warning(0.999, 2150)

    assert warning is not None
    assert "WARNING" in warning
    assert "11.6%" in warning


def test_no_warning_when_residual_is_negligible():
    assert ema_warning(0.99, 2150) is None
    assert ema_warning(0.999, 10000) is None
