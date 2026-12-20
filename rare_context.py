"""Refresh the extra training slots with class-balanced, atypical scene views."""
import csv
import math

import torch
from torch.nn import functional as F

from train_accuracy import read_json, sha256


def load_deciles(run, ids, labels):
    path = run / "weights.csv"
    cfg = read_json(run / "weighted/96-small/config.json")
    if cfg["split_sha256"] != sha256(run / "split.json") or cfg["weight_sha256"] != sha256(path):
        raise ValueError("Expected the training-only border scores from this split")
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if [int(r["id"]) for r in rows] != ids or [int(r["label"]) for r in rows] != labels.tolist():
        raise ValueError("Border scores do not align with training examples")
    return torch.tensor([int(r["decile"]) for r in rows])


def schedule(labels, bins, epochs, count=620, seed=6449):
    """Half the extra slots come from the lowest 20% in each class, half from the rest."""
    if count % 2 or bins.shape != labels.shape or not ((bins >= 0) & (bins < 10)).all():
        raise ValueError("Invalid replay budget or deciles")
    gen = torch.Generator().manual_seed(seed)
    groups = [torch.where((labels == k) & mask)[0]
              for k in labels.unique() for mask in (bins < 2, bins >= 2)]
    if min(map(len, groups)) < count // 2:
        raise ValueError("Not enough unique training samples per stratum")
    return torch.stack([torch.cat([g[torch.randperm(len(g), generator=gen)[:count // 2]]
                                  for g in groups]) for _ in range(epochs)])


def scene_views(x, donor, generator):
    """Resample the scene once. Donors contribute color statistics, never pixels or labels."""
    n = len(x)
    u = torch.rand((n, 6), device=x.device, generator=generator)
    scale = .84 + .32 * u[:, 0]
    angle = (u[:, 1] - .5) * math.radians(16)
    c, s = angle.cos() * scale, angle.sin() * scale
    flip = torch.where(u[:, 2] < .5, -1., 1.)
    dx, dy = ((u[:, 3:5] - .5) * .25).unbind(1)
    theta = torch.stack([flip * c, -s, dx, flip * s, c, dy], 1).reshape(n, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    view = F.grid_sample(x.float(), grid, padding_mode="reflection", align_corners=False)
    std, mean = torch.std_mean(view, (2, 3), keepdim=True)
    other_std, other_mean = torch.std_mean(donor.float(), (2, 3), keepdim=True)
    gain = (other_std / std.clamp_min(.01)).clamp(.65, 1.5)
    strength = .45 * u[:, 5, None, None, None]
    return torch.lerp(view, (view - mean) * gain + other_mean, strength).clamp(0, 1).to(x.dtype)


def make_replay(labels, bins, epochs):
    draws = schedule(labels, bins, epochs)
    donors = torch.stack([torch.randperm(len(labels), generator=torch.Generator().manual_seed(9150 + i))
                          [:draws.size(1)] for i in range(epochs)])

    def refresh(loader, epoch):
        images = loader.images
        gen = torch.Generator(device=images.device).manual_seed(19310 + epoch)
        x = images[draws[epoch - 1].to(images.device)]
        donor = images[donors[epoch - 1].to(images.device)]
        return loader.normalize(scene_views(x, donor, gen)).contiguous(memory_format=torch.channels_last)

    return draws, refresh
