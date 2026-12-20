"""Batched CIFAR AutoAugment, after crop/flip and before the *one* base Cutout.

Table 7 of https://arxiv.org/abs/1805.09501, not the larger 95-entry pool
currently in tensorflow/models/research/autoaugment/policies.py. We use
torchvision's transcription of the 25 pairs, but the CIFAR magnitude rules
from the authors' augmentation_transforms.py (not ImageNet-sized translates).
The GPU path replays a fixed-shape torch graph, without per-image CPU work.
"""

from functools import lru_cache

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms import AutoAugment, AutoAugmentPolicy


POLICIES = AutoAugment(AutoAugmentPolicy.CIFAR10).policies
_OPS = ("Identity", "Invert", "Solarize", "Posterize", "AutoContrast", "Equalize",
        "Brightness", "Color", "Contrast", "Sharpness",
        "TranslateX", "TranslateY", "Rotate", "ShearY")
# Original 45k split, seed 42. Other training splits must pass their own statistics.
_MEAN = (0.49183994411950466, 0.48254120242766474, 0.44681959320000963)
_STD = (0.24705073477734754, 0.24354212642460368, 0.26169221691019606)


def _geometry(name, magnitude):
    # Make the small set of nearest-neighbor index maps once, not for each RGB
    # image. 1024 is the transparent pixel in the reference's RGBA transforms.
    grid = Image.fromarray(np.arange(1024, dtype=np.int32).reshape(32, 32))
    if name == "Rotate":
        result = grid.rotate(3 * magnitude, fillcolor=1024)
    else:
        matrix = (1, 0, magnitude if name == "TranslateX" else 0,
                  0.03 * magnitude if name == "ShearY" else 0, 1,
                  magnitude if name == "TranslateY" else 0)
        result = grid.transform(grid.size, Image.Transform.AFFINE, matrix, fillcolor=1024)
    return np.asarray(result).reshape(-1)


@lru_cache(maxsize=8)
def _constants(device, mean, std):
    maps = [np.arange(1024)]
    # Each draw in [0,20) jointly encodes an independent 1/10 probability
    # threshold and a fair sign bit. Entry zero is always an identity.
    table = np.zeros((2, len(POLICIES), 20, 3), dtype=np.int64)
    for policy, pair in enumerate(POLICIES):
        for stage, (name, prob, level) in enumerate(pair):
            for sign in (-1, 1):
                grid = 0
                if name in ("TranslateX", "TranslateY", "Rotate", "ShearY"):
                    grid = len(maps)
                    maps.append(_geometry(name, sign * level))
                start = 0 if sign < 0 else 10
                table[stage, policy, start:start + round(prob * 10)] = (
                    _OPS.index(name), level or 0, grid)
    return (torch.as_tensor(table, device=device), torch.as_tensor(np.stack(maps), device=device),
            torch.tensor(mean, device=device).view(1, 3, 1, 1),
            torch.tensor(std, device=device).view(1, 3, 1, 1))


def _equalize(rgb, high):
    # PIL ImageOps.equalize: exclude the count of the highest occupied
    # bin and use the exclusive CDF, including its integer round-off.
    pixels = rgb.flatten(2).long()
    hist = torch.zeros((*pixels.shape[:2], 256), device=rgb.device, dtype=torch.int32)
    hist.scatter_add_(2, pixels, torch.ones_like(pixels, dtype=hist.dtype))
    step = (1024 - hist.gather(2, high.reshape(-1, 3, 1).long())) // 255
    lut = (hist.cumsum(2, dtype=hist.dtype) - hist + step // 2) // step.clamp_min(1)
    mapped = torch.where(step > 0, lut.gather(2, pixels).clamp_max(255), pixels)
    return mapped.view_as(rgb).float()


def _apply(rgb, alpha, choice, maps):
    op, level, grid = choice.T
    op = op[:, None, None, None]
    level = level[:, None, None, None]

    def is_op(name):
        return op == _OPS.index(name)

    # Inverse-map all geometric transforms in one gather. Preserve the alpha
    # mask between transforms unless PIL explicitly converts back from RGB.
    source = maps[grid]
    rgba = torch.cat((rgb, alpha), 1).flatten(2)
    rgba = F.pad(rgba, (0, 1)).gather(2, source[:, None].expand(-1, 4, -1))
    rgba = rgba.view(-1, 4, 32, 32)
    rgb, alpha = rgba[:, :3], rgba[:, 3:]
    alpha = torch.where((op >= 1) & (op <= 5), 1., alpha)

    low, high = torch.aminmax(rgb.flatten(2), dim=2, keepdim=True)
    low, high = low.unsqueeze(-1), high.unsqueeze(-1)
    stretch = ((rgb - low) * 255 / (high - low).clamp_min(1)).floor()
    result = torch.where(is_op("AutoContrast") & (high > low), stretch, rgb)
    result = torch.where(is_op("Equalize"), _equalize(rgb, high), result)
    invert = is_op("Invert") | (is_op("Solarize") & (rgb >= 256 - level * 256 // 10))
    result = torch.where(invert, 255 - rgb, result)
    # The sole Posterize has level 7: 4 - floor(4 * 7/10) = two bits.
    result = torch.where(is_op("Posterize"), (rgb / 64).floor() * 64, result)

    # PIL's RGB to luminance and ImageFilter.SMOOTH, with unchanged borders.
    r, g, b = rgb.split(1, 1)
    gray = ((19595 * r + 38470 * g + 7471 * b + 32768) / 65536).floor()
    center = rgb[:, :, 1:-1, 1:-1]
    blurred = ((F.avg_pool2d(rgb, 3, stride=1, divisor_override=1) + 4 * center) / 13).round()
    smooth = rgb + F.pad(blurred - center, (1,) * 4)
    base = torch.where(is_op("Color"), gray, 0.)
    base = torch.where(is_op("Contrast"), (gray.mean((2, 3), keepdim=True) + .5).floor(), base)
    base = torch.where(is_op("Sharpness"), smooth, base)
    factor = (10 + 18 * level).float() / 100
    enhanced = (base + factor * (rgb - base)).clamp_(0, 255).floor_()
    return torch.where((op >= 6) & (op <= 9), enhanced, result), alpha


def _transform(x, draws, constants):
    table, maps, mean, std = constants
    rgb = ((x.float() * std + mean) * 255).round().clamp_(0, 255)
    alpha = torch.ones_like(rgb[:, :1])
    policies = draws[0] % len(POLICIES)
    first = table[0, policies, draws[1] % 20]
    second = table[1, policies, draws[2] % 20]
    for choices in (first, second):
        rgb, alpha = _apply(rgb, alpha, choices, maps)
    # A skipped pair must not quantize normalized zero-padding or the input.
    skipped = (first[:, 0] == 0) & (second[:, 0] == 0)
    result = torch.where(skipped[:, None, None, None], x, ((rgb / 255 - mean) / std) * alpha)
    return result.to(dtype=x.dtype).contiguous(memory_format=torch.channels_last)


@lru_cache(maxsize=8)
def _capture(device, dtype, count, mean, std, stream):
    constants = _constants(device, mean, std)
    images = torch.zeros((count, 3, 32, 32), device=device, dtype=dtype).to(
        memory_format=torch.channels_last)
    draws = torch.zeros((3, count), device=device, dtype=torch.int64)
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(stream)
    with torch.cuda.stream(capture_stream):
        _transform(images, draws, constants)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        result = _transform(images, draws, constants)
    # Keep the graph's external inputs alive even if the constants cache evicts them.
    return graph, images, draws, result, constants


@torch.no_grad()
def autoaugment(x, seed, mean=_MEAN, std=_STD):
    """Return a new normalized NCHW batch, without consuming the training RNG."""
    if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or not x.is_floating_point() or not len(x):
        raise ValueError("Expected a nonempty floating-point NCHW CIFAR RGB batch")
    mean, std = tuple(mean), tuple(std)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    # 100 is divisible by both 25 policies and 20 probability/sign bins.
    draws = torch.randint(100, (3, len(x)), device=x.device, generator=rng)
    if not x.is_cuda:
        return _transform(x, draws, _constants(x.device, mean, std))
    graph, images, decisions, result, _ = _capture(
        x.device, x.dtype, len(x), mean, std, torch.cuda.current_stream(x.device))
    images.copy_(x)
    decisions.copy_(draws)
    graph.replay()
    return result.clone()  # A later replay must never mutate a batch in use.
