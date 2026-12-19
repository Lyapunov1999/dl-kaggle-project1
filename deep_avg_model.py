"""Four-stage, preactivation CIFAR residual model with average downsampling."""

import torch
from torch import nn
from torch.nn import functional as F


class PreActivationBlock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(input_channels)
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False)
        self.projection = (
            nn.Conv2d(input_channels, output_channels, 1, bias=False)
            if input_channels != output_channels
            else None
        )

    def forward(self, inputs):
        activated = F.relu(self.norm1(inputs))
        residual = self.conv1(activated)
        residual = self.conv2(F.relu(self.norm2(residual)))
        shortcut = inputs if self.projection is None else self.projection(activated)
        return residual + shortcut


class DeepAvgResNet(nn.Module):
    """Classify normalized NCHW RGB images without test-domain adaptation."""

    widths = (48, 96, 160, 224)
    blocks = (3, 3, 2, 3)

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, self.widths[0], 3, padding=1, bias=False)
        input_channels = self.widths[0]
        stages = []
        for stage_index, (width, block_count) in enumerate(zip(self.widths, self.blocks, strict=True)):
            layers = [] if stage_index == 0 else [nn.AvgPool2d(2)]
            for _ in range(block_count):
                layers.append(PreActivationBlock(input_channels, width))
                input_channels = width
            stages.append(nn.Sequential(*layers))
        self.stages = nn.Sequential(*stages)
        self.output_norm = nn.BatchNorm2d(input_channels)
        self.classifier = nn.Linear(input_channels, 10)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, inputs):
        features = self.stages(self.stem(inputs))
        features = F.relu(self.output_norm(features))
        return self.classifier(torch.mean(features, dim=(2, 3)))
