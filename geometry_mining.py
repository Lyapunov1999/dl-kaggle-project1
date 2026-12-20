"""Mine transformation-sensitive training examples using only the frozen parent."""

import csv
import math

import torch
from torch.nn import functional as F

from train_accuracy import sha256


# Angle in degrees, sampling scale, horizontal and vertical offset in pixels.
VIEWS = ((0, 1., -3, 0), (0, 1., 3, 0), (0, 1., 0, -3), (0, 1., 0, 3),
         (-10, 1., 0, 0), (10, 1., 0, 0), (0, .85, 0, 0), (0, 1.15, 0, 0))


def warp(batch, params):
    angle, scale, dx, dy = params
    c, s = scale * math.cos(math.radians(angle)), scale * math.sin(math.radians(angle))
    theta = torch.tensor([[c, -s, dx / 16], [s, c, dy / 16]], device=batch.device, dtype=torch.float32)
    grid = F.affine_grid(theta.expand(len(batch), -1, -1), batch.shape, align_corners=False)
    result = F.grid_sample(batch.float(), grid, align_corners=False, padding_mode="reflection")
    return result.to(batch.dtype).contiguous(memory_format=torch.channels_last)


def margin(logits, labels):
    true_scores = logits.gather(1, labels[:, None]).flatten()
    competing = logits.scatter(1, labels[:, None], -torch.inf).amax(1)
    return true_scores - competing


def select(clean, misses, worst, labels, cap=300):
    """Choose real flips, then fill each class with the lowest-margin correct predictions."""
    chosen = []
    for label in labels.unique():
        idx = torch.where((labels == label) & clean)[0]
        if len(idx) < cap:
            raise ValueError("Not enough initially correct training examples in a class")
        ranked = idx[worst[idx].argsort(stable=True)]
        changed = misses[ranked] > 0
        chosen.append(torch.cat((ranked[changed], ranked[~changed]))[:cap])
    return torch.cat(chosen)


@torch.no_grad()
def mine(model, pixels, target, ids, run, weights):
    model.eval()
    count = len(target)
    clean = torch.empty(count, dtype=torch.bool, device=pixels.device)
    misses = torch.zeros_like(target)
    worst = torch.full((count,), torch.inf, device=pixels.device)
    view = torch.zeros_like(target)
    transformed = torch.empty_like(pixels)
    with torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, count, 512):
            part = slice(start, start + 512)
            x, y = pixels[part], target[part]
            clean[part] = model(x).argmax(1) == y
            for i, params in enumerate(VIEWS):
                batch = warp(x, params)
                logits = model(batch).float()
                gap = margin(logits, y)
                misses[part] += logits.argmax(1) != y
                update = gap < worst[part]
                transformed[part] = torch.where(update[:, None, None, None], batch, transformed[part])
                worst[part] = torch.minimum(worst[part], gap)
                view[part] = torch.where(update, i, view[part])
    if not torch.isfinite(worst).all():
        raise ValueError("Nonfinite margin during training-only mining")
    extra = select(clean, misses, worst, target)
    selected = torch.zeros_like(clean)
    selected[extra] = True
    # Existing class mass is 4500. Add one unit per mined view, without applying
    # the original hard-example multiplier a second time.
    mass = torch.bincount(target, weights=weights.double()) + target[extra].bincount()
    path = run / "geometry.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("id", "clean_correct", "misses", "view", "margin", "selected"))
        writer.writerows(zip(ids, clean.long().tolist(), misses.tolist(), view.tolist(), worst.tolist(),
                             selected.long().tolist(), strict=True))
    report = dict(views=[list(p) for p in VIEWS], extra_per_class=300, original_correct=int(clean.sum()),
                  flips=int((clean & (misses > 0)).sum()), selected_flips=int((misses[extra] > 0).sum()),
                  selected=len(extra), draw_mass=mass.tolist(), sha256=sha256(path))
    print(report, flush=True)
    return extra, transformed[extra], report
