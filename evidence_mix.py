"""Training-only evidence-guided mixing for Airbench's max-pooled spatial map."""

import torch
from torch.nn import functional as F


def protection(maps, targets, weights):
    """Count the positive contribution of channel maxima at each spatial location.

    This is a coarse attribution, not an object segmentation. If no cell has
    positive evidence, protect the entire input rather than corrupt the label.
    """
    _, _, height, width = maps.shape
    values, indices = maps.float().flatten(2).max(2)
    positive = (values * weights[targets].float()).clamp_min(0)
    importance = values.new_zeros((len(maps), height * width))
    importance.scatter_add_(1, indices, positive)
    # Preserve the five strongest cells on the 3x3 grid, and ties at the cutoff.
    threshold = importance.topk(5, dim=1).values[:, -1:]
    mask = (importance >= threshold).view(-1, 1, height, width)
    return F.interpolate(mask.float(), size=32, mode="bilinear", align_corners=False)


@torch.no_grad()
def compute_masks(model, pixels, labels):
    trunk = model[:-4].eval()
    with torch.autocast("cuda", dtype=torch.float16):
        return torch.cat([protection(trunk(x), y, model[-2].weight).half()
                          for x, y in zip(pixels.split(512), labels.split(512), strict=True)])


def blend(source, donor, keep, strength):
    """Blur donor detail before mixing, preserving high-evidence pixels exactly."""
    smooth = F.avg_pool2d(donor.float(), 5, stride=1, padding=2, count_include_pad=False)
    return torch.lerp(source.float(), smooth, (1 - keep.float()) * strength).to(source.dtype)
