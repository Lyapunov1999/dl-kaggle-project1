"""CIFAR Shake-Shake-Image ResNet-26 (Gastaldi, arXiv:1705.07485).

Architecture and shortcut convention: https://github.com/xgastaldi/shake-shake
(models/shakeshake.lua and models/shakeshakeblock.lua, CIFAR-10 path).
"""

import torch
from torch import nn
from torch.nn import functional as F


def _image_weights(features):
    return torch.rand((len(features), 1, 1, 1), device=features.device, dtype=features.dtype)


class ShakeMix(torch.autograd.Function):
    """Stochastic training rule, intentionally not the derivative of the sampled forward."""

    @staticmethod
    def forward(ctx, first, second):
        alpha = _image_weights(first)
        return torch.lerp(second, first, alpha)

    @staticmethod
    def backward(ctx, gradient):
        # A fresh draw per image, *not* the forward alpha. No branch activations
        # need to be saved for this backward pass.
        beta = _image_weights(gradient)
        return gradient * beta, gradient * (1 - beta)


class ShiftedProjection(nn.Module):
    """Two half-width projections of the preactivated input, then a shared BN."""

    def __init__(self, inputs, channels, stride):
        super().__init__()
        # A 1x1 average pool at stride s followed by a 1x1 convolution is
        # exactly a strided 1x1 convolution. This also covers the 16->32 stem.
        self.direct = nn.Conv2d(inputs, channels // 2, 1, stride=stride, bias=False)
        self.shifted = nn.Conv2d(inputs, channels // 2, 1, stride=stride, bias=False)
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, activated):
        # Torch7 SpatialZeroPadding(1, -1, 1, -1): shift content right and
        # down before subsampling. The TensorFlow AutoAugment port shifts left/up.
        shifted = F.pad(activated, (1, -1, 1, -1))
        return self.norm(torch.cat((self.direct(activated), self.shifted(shifted)), dim=1))


def _branch(inputs, channels, stride):
    return nn.Sequential(
        nn.Conv2d(inputs, channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
    )


class ShakeBlock(nn.Module):
    def __init__(self, inputs, channels, stride):
        super().__init__()
        self.branch1 = _branch(inputs, channels, stride)
        self.branch2 = _branch(inputs, channels, stride)
        self.projection = None if inputs == channels and stride == 1 else ShiftedProjection(
            inputs, channels, stride
        )

    def forward(self, x):
        # Share only the first non-parametric ReLU; an identity skip must
        # preserve negative values. There is no post-addition ReLU in a block.
        activated = F.relu(x)
        skip = x if self.projection is None else self.projection(activated)
        first, second = self.branch1(activated), self.branch2(activated)
        mixed = ShakeMix.apply(first, second) if self.training else (first + second) * 0.5
        return skip + mixed


class Shake26(nn.Module):
    """Three four-block stages with widths w, 2w, 4w; normalized RGB -> 10 logits."""

    def __init__(self, width=32):
        super().__init__()
        if width not in (32, 40):
            raise ValueError("Supported course widths are 32 and 40")
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16))
        stages = []
        inputs = 16
        for channels, stride in ((width, 1), (2 * width, 2), (4 * width, 2)):
            stages.append(nn.Sequential(
                ShakeBlock(inputs, channels, stride),
                *(ShakeBlock(channels, channels, 1) for _ in range(3)),
            ))
            inputs = channels
        self.stages = nn.Sequential(*stages)
        self.classifier = nn.Linear(inputs, 10)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        x = self.stages(self.stem(x))
        return self.classifier(F.relu(x).mean((2, 3)))
