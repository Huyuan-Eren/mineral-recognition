import torch
import torch.nn as nn

from training.bn_fuse import fuse_conv_bn


def test_fuse_conv_bn_matches_original_output():
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
    bn = nn.BatchNorm2d(4)
    with torch.no_grad():
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.5, 1.5)
        bn.weight.normal_()
        bn.bias.normal_()

    model = nn.Sequential(conv, bn).eval()
    inputs = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        expected = model(inputs)

    fuse_conv_bn(model)
    with torch.no_grad():
        actual = model(inputs)

    assert isinstance(model[1], nn.Identity)
    assert torch.allclose(expected, actual, atol=1e-5, rtol=1e-4)
