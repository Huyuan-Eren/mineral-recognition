import torch
import torch.nn as nn


def fuse_conv_bn(module: nn.Module) -> None:
    previous_conv = None
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            previous_conv = name
        elif isinstance(child, nn.BatchNorm2d) and previous_conv is not None:
            conv = getattr(module, previous_conv)
            with torch.no_grad():
                std = torch.sqrt(child.running_var + child.eps)
                scale = child.weight / std
                conv.weight.mul_(scale.reshape(-1, 1, 1, 1))
                if conv.bias is None:
                    conv.bias = nn.Parameter(torch.zeros(conv.out_channels))
                conv.bias.data = (
                    (conv.bias.data - child.running_mean) * scale + child.bias
                )
            setattr(module, name, nn.Identity())
            previous_conv = None
        else:
            fuse_conv_bn(child)
            previous_conv = None
