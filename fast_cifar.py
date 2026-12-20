"""Compact CIFAR-10 residual network and training methods.

Inspired by Keller Jordan's Airbench96 (https://arxiv.org/abs/2404.00498).
The original recipe is at
https://github.com/KellerJordan/cifar10-airbench/blob/master/legacy/airbench96.py
(MIT); this model uses narrower layers for the project's 5M-parameter limit.
"""

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_WIDTHS = (64, 256, 384)


def _convolution(in_channels, out_channels):
    conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
    nn.init.dirac_(conv.weight[:min(in_channels, out_channels)])
    return conv


def _normalization(channels):
    norm = nn.BatchNorm2d(channels)
    norm.weight.requires_grad_(False)
    return norm


class ResidualStage(nn.Module):
    def __init__(self, in_channels, channels, *, ceil_mode=False):
        super().__init__()
        self.downsample = nn.Sequential(
            _convolution(in_channels, channels),
            nn.MaxPool2d(2, ceil_mode=ceil_mode),
            _normalization(channels),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            _convolution(channels, channels),
            _normalization(channels),
            nn.GELU(),
            _convolution(channels, channels),
            _normalization(channels),
        )

    def forward(self, x):
        skip = self.downsample(x)
        return F.gelu(skip + self.residual(skip))


class FastCifarResNet(nn.Module):
    def __init__(self, widths=DEFAULT_WIDTHS, *, pooling="floor"):
        super().__init__()
        if len(widths) != 3 or any(width < 1 for width in widths):
            raise ValueError("The architecture needs three positive stage widths")
        if pooling not in ("floor", "ceil"):
            raise ValueError("First pooling mode must be floor or ceil")
        # Two filters per 2x2 RGB principal component (positive and negative).
        self.whitening = nn.Conv2d(3, 24, kernel_size=2)
        nn.init.zeros_(self.whitening.bias)
        self.whitening.weight.requires_grad_(False)
        # Whitening yields 31x31. Keeping the partial first pooling windows gives
        # 16 -> 8 -> 4 instead of 15 -> 7 -> 3, without adding a learned layer.
        self.stages = nn.Sequential(
            ResidualStage(24, widths[0], ceil_mode=pooling == "ceil"),
            ResidualStage(widths[0], widths[1]),
            ResidualStage(widths[1], widths[2]),
        )
        self.classifier = nn.Linear(widths[-1], 10, bias=False)

    def forward(self, x):
        x = self.stages(F.gelu(self.whitening(x)))
        return self.classifier(x.amax(dim=(2, 3))) / 9


@torch.no_grad()
def initialize_whitening(model, normalized_training_images):
    """Estimate a local RGB patch basis using only non-augmented training images."""
    images = normalized_training_images[:4096]
    if images.ndim != 4 or images.shape[1:] != (3, 32, 32) or len(images) == 0:
        raise ValueError("Whitening needs nonempty NCHW RGB 32x32 training images")
    # Accumulate over small chunks rather than retaining every overlapping patch.
    covariance = torch.zeros((12, 12), device=images.device)
    patch_count = 0
    for chunk in images.split(128):
        patches = F.unfold(chunk.float(), kernel_size=2).transpose(1, 2).reshape(-1, 12)
        covariance.addmm_(patches.T, patches)
        patch_count += len(patches)
    eigenvalues, eigenvectors = torch.linalg.eigh((covariance / patch_count).cpu().double())
    basis = eigenvectors.T / (eigenvalues.clamp_min(0) + 5e-4).sqrt()[:, None]
    filters = torch.cat((basis, -basis)).reshape_as(model.whitening.weight)
    model.whitening.weight.copy_(filters)


def make_optimizer(model, batch_size, total_steps, lr=9.0, weight_decay=0.012):
    """Construct Nesterov SGD for mean cross entropy and a per-step LR schedule."""
    if batch_size < 1 or total_steps < 1 or lr <= 0 or weight_decay < 0:
        raise ValueError("Training needs positive batch size, steps and LR, and nonnegative decay")
    momentum = 0.85
    scale = 1024 * (1 + 1 / (1 - momentum))
    step_size = lr * batch_size / scale
    shrinkage = weight_decay * batch_size / scale
    norm_biases = {
        module.bias for module in model.modules() if isinstance(module, nn.BatchNorm2d)
    }
    weights = [p for p in model.parameters() if p.requires_grad and p not in norm_biases]
    fast_step_size = 64 * step_size
    optimizer = torch.optim.SGD(
        [
            {"params": weights, "lr": step_size, "weight_decay": shrinkage / step_size},
            {
                "params": [p for p in model.parameters() if p in norm_biases and p.requires_grad],
                "lr": fast_step_size,
                "weight_decay": shrinkage / fast_step_size,
            },
        ],
        momentum=momentum,
        nesterov=True,
        fused=next(model.parameters()).is_cuda,
    )
    warmup_steps = max(1, int(total_steps * 0.1))

    def learning_rate_multiplier(step):
        if step < warmup_steps:
            return 0.2 + 0.8 * step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_multiplier)


class Lookahead:
    """Periodically move the live model toward a moving average of its state."""

    def __init__(self, model):
        self.average = {
            name: value.clone() for name, value in model.state_dict().items()
            if value.is_floating_point()
        }

    @torch.no_grad()
    def step(self, model, progress):
        average_weight = 0.95 ** 5 * min(1.0, progress) ** 3
        for name, value in model.state_dict().items():
            if name in self.average:
                average = self.average[name]
                average.lerp_(value, 1 - average_weight)
                value.copy_(average)


def augment_batch(inputs, cutout=12, translate=4, *, flip_mask=None, before_cutout=None):
    """Flip, reflect-pad/crop and mask each normalized training image independently."""
    size = inputs.size(-1)
    device, count = inputs.device, len(inputs)
    axis = torch.arange(size, device=device)
    sample = torch.arange(count, device=device)[:, None, None]
    offsets = torch.randint(0, 2 * translate + 1, (count, 2), device=device)
    # Keep the random stream for crops, Cutout and shuffling paired across flip policies.
    flip_draw = torch.rand((count, 1, 1), device=device)
    flipped = flip_draw < 0.5 if flip_mask is None else flip_mask.reshape(count, 1, 1)
    rows = axis[None, :, None] + offsets[:, 0, None, None]
    cols = torch.where(flipped, size - 1 - axis, axis) + offsets[:, 1, None, None]
    padded = F.pad(inputs, (translate,) * 4, mode="reflect")
    cropped = padded.permute(0, 2, 3, 1)[sample, rows, cols]
    if before_cutout is not None:
        cropped = before_cutout(cropped.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    if cutout:
        corners = torch.randint(0, size - cutout + 1, (count, 2), device=device)
        mask_y = axis[None] - corners[:, :1]
        mask_x = axis[None] - corners[:, 1:]
        inside_y = (mask_y >= 0) & (mask_y < cutout)
        inside_x = (mask_x >= 0) & (mask_x < cutout)
        cropped.masked_fill_((inside_y[:, :, None] & inside_x[:, None, :]).unsqueeze(-1), 0)
    return cropped.permute(0, 3, 1, 2)


def evaluation_logits(model, inputs, tta=2):
    """Average logits over the configured deterministic views of each image."""
    logits = model(inputs).float()
    if tta == 0:
        return logits
    mirrored = (logits + model(inputs.flip(-1)).float()) * 0.5
    if tta == 1:
        return mirrored
    if tta != 2:
        raise ValueError("tta must be 0 (none), 1 (mirror) or 2 (mirror and shift)")
    size = inputs.size(-1)
    padded = F.pad(inputs, (1,) * 4, mode="reflect")
    for corner in (0, 2):
        shifted = padded[:, :, corner:corner + size, corner:corner + size]
        mirrored = mirrored + 0.25 * (model(shifted).float() + model(shifted.flip(-1)).float())
    return mirrored * 0.5
