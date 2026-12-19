"""Tensor-native strong views and prediction consistency for CIFAR images."""

import math

import torch
from torch.nn import functional as F


def augment_view(inputs, severity=0.5):
    """Mix a normalized RGB batch with image-wise geometric and color transforms.

    This is AugMix-inspired rather than the published AugMix policy: both
    branches are short tensor transforms, and the anchor is already cropped
    and flipped. Call twice to draw two independent strong views.
    """
    if not 0 <= severity <= 1:
        raise ValueError("Augmentation severity must be between 0 and 1")
    if severity == 0:
        return inputs

    # Sample in FP32; e.g. CPU grid_sample does not support FP16 inputs.
    images = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
    rotation, zoom, contrast, brightness, saturation, branch_mix, view_mix = torch.rand(
        (7, len(images)), device=images.device, dtype=images.dtype
    ).unbind()

    angle = (2 * rotation - 1) * (math.pi / 9) * severity
    inverse_scale = ((2 * zoom - 1) * 0.28 * severity).exp()
    cosine = angle.cos() * inverse_scale
    sine = angle.sin() * inverse_scale
    zero = torch.zeros_like(cosine)
    affine = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1).reshape(-1, 2, 3)
    grid = F.affine_grid(affine, images.shape, align_corners=False)
    geometry = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)

    channel_mean = images.mean(dim=(2, 3), keepdim=True)
    contrast_gain = (1 + (2 * contrast - 1) * 0.4 * severity).view(-1, 1, 1, 1)
    color = channel_mean + contrast_gain * (images - channel_mean)
    # In standardized RGB, interpolate between the channel average and the
    # original channels to change saturation without needing dataset stats.
    gray = color.mean(dim=1, keepdim=True)
    saturation_gain = (1 + (2 * saturation - 1) * 0.5 * severity).view(-1, 1, 1, 1)
    brightness_offset = ((2 * brightness - 1) * 0.4 * severity).view(-1, 1, 1, 1)
    color = gray + saturation_gain * (color - gray) + brightness_offset

    mixed = torch.lerp(geometry, color, branch_mix.view(-1, 1, 1, 1))
    mix_strength = (0.25 + 0.5 * view_mix).view(-1, 1, 1, 1)
    return torch.lerp(images, mixed, mix_strength).to(inputs.dtype)


def consistency_loss(anchor_logits, strong1_logits, strong2_logits):
    """Three-way Jensen–Shannon divergence, with gradients to all views."""
    logits = torch.stack((anchor_logits, strong1_logits, strong2_logits)).float()
    log_probabilities = F.log_softmax(logits, dim=-1)
    log_mixture = torch.logsumexp(log_probabilities, dim=0) - math.log(3)
    divergences = (log_probabilities.exp() * (log_probabilities - log_mixture)).sum(dim=-1)
    return divergences.mean().clamp_min(0)
