"""Small-image Res2Net with an Airbench-style whitening stem and stage fusion.

The intra-block feature hierarchy is adapted from Res2Net (arXiv:1904.01169).
Unlike its ImageNet backbone, this network keeps 16×16, 8×8 and 4×4 stages
and pools all three stages for classification.
"""

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_WIDTHS = (96, 192, 384)
DEFAULT_BLOCKS = (2, 2, 2)
SCALE_GROUPS = 4


class Res2Block(nn.Module):
    """Build progressively larger receptive fields with cascaded 3×3 paths."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Keep split convolutions aligned for mixed-precision Tensor Cores.
        group_width = max(8, 8 * round(out_channels / (8 * SCALE_GROUPS)))
        inner_channels = group_width * SCALE_GROUPS
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, inner_channels, 1, bias=False),
            nn.BatchNorm2d(inner_channels),
            nn.ReLU(inplace=True),
        )
        self.paths = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(group_width, group_width, 3, padding=1, bias=False),
                nn.BatchNorm2d(group_width),
                nn.ReLU(inplace=True),
            )
            for _ in range(SCALE_GROUPS - 1)
        )
        self.project = nn.Sequential(
            nn.Conv2d(inner_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        # Start each block close to its skip path.
        nn.init.zeros_(self.project[-1].weight)
        self.shortcut = nn.Identity() if in_channels == out_channels else nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, inputs):
        groups = self.expand(inputs).chunk(SCALE_GROUPS, dim=1)
        # The first spatial path uses its own split. Later paths also receive
        # the preceding path, giving 3×3, 5×5 and 7×7 receptive fields.
        paths = iter(self.paths)
        features = [next(paths)(groups[0])]
        for path, group in zip(paths, groups[1:-1], strict=True):
            features.append(path(group + features[-1]))
        features.append(groups[-1])  # 1×1 path keeps fine features directly.
        return F.relu(self.shortcut(inputs) + self.project(torch.cat(features, dim=1)), inplace=True)


class MultiScaleCifarResNet(nn.Module):
    """Combine per-block spatial scales with pooled descriptors of all stages."""

    def __init__(self, widths=DEFAULT_WIDTHS, blocks=DEFAULT_BLOCKS):
        super().__init__()
        if len(widths) != 3 or len(blocks) != 3 or min(*widths, *blocks) < 1:
            raise ValueError("MultiScaleCifarResNet needs three positive widths and block counts")

        # Initialize its signed 2×2 patch filters from the training split.
        self.whitening = nn.Conv2d(3, 24, kernel_size=2)
        self.whitening.weight.requires_grad_(False)
        nn.init.zeros_(self.whitening.bias)
        self.stem = nn.Sequential(
            nn.Conv2d(24, widths[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        stages = []
        in_channels = widths[0]
        for index, (width, count) in enumerate(zip(widths, blocks, strict=True)):
            units: list[nn.Module] = [nn.AvgPool2d(2)] if index else []
            for _ in range(count):
                units.append(Res2Block(in_channels, width))
                in_channels = width
            stages.append(nn.Sequential(*units))
        self.stages = nn.ModuleList(stages)
        self.readout = nn.ModuleList(nn.LayerNorm(2 * width) for width in widths)
        self.classifier = nn.Linear(2 * sum(widths), 10)

    def forward(self, inputs):
        features = self.stem(F.gelu(self.whitening(inputs)))
        descriptors = []
        for stage, normalize in zip(self.stages, self.readout, strict=True):
            features = stage(features)
            pooled = torch.cat((features.mean((2, 3)), features.amax((2, 3))), dim=1)
            descriptors.append(normalize(pooled))
        return self.classifier(torch.cat(descriptors, dim=1))
