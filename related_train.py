"""Build minibatch study groups solely from the fitting split and its out-of-fold errors."""

import csv

import torch
from torch.nn import functional as F

from train_accuracy import sha256
from experiment import write_json


def find_groups(features, labels, votes):
    """One anchor, two reliable same-class neighbors and a lookalike from the recurring rival class."""
    anchors = torch.where((votes == votes[:, :1]).all(1) & (votes[:, 0] != labels))[0]
    reliable = (votes == labels[:, None]).sum(1) >= 2
    bank = F.normalize(features.float() - features.float().mean(0))
    selected = []
    for idx in anchors.split(128):
        sim = bank[idx] @ bank.T
        same = reliable & (labels[idx, None] == labels)
        rival = reliable & (votes[idx, :1] == labels)
        pos, pi = sim.masked_fill(~same, -torch.inf).topk(2, dim=1)
        neg, ni = sim.masked_fill(~rival, -torch.inf).max(1)
        if not torch.isfinite(pos).all() or not torch.isfinite(neg).all():
            raise ValueError("Insufficient correctly predicted same-class or rival neighbors")
        selected.append(torch.column_stack((idx, pi, ni)))
    return torch.cat(selected)


def replay_weights(weights, labels, groups):
    """Keep every original draw; cap extra influence for images selected by many anchors."""
    repeats = groups.flatten().bincount(minlength=len(labels))
    extra = repeats.clamp_min(1).float().reciprocal()
    total = torch.bincount(labels, weights=weights + repeats * extra)
    scale = ((len(labels) + groups.numel()) / len(total)) / total
    return weights * scale[labels], extra * scale[labels]


@torch.no_grad()
def mine_groups(model, pixels, y, records, run, weights):
    # Stage 2 still contains local visual information. Do not use held-out images to query this bank.
    extractor = model[:4].eval()
    features = []
    with torch.autocast("cuda", dtype=torch.float16):
        for part in pixels.split(512):
            fmap = extractor(part)
            features.append(torch.cat((fmap.mean((2, 3)), fmap.amax((2, 3)) * .25), dim=1))
    votes = torch.tensor([[int(r[f"pred{epoch}"]) for epoch in (12, 15, 18)] for r in records], device=y.device)
    groups = find_groups(torch.cat(features), y, votes)
    ids = [int(r["id"]) for r in records]
    path = run / "training_groups.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["anchor_id", "label", "positive_1", "positive_2", "rival_id", "rival_label"])
        for a, b, c, d in groups.cpu().tolist():
            writer.writerow([ids[a], records[a]["true_label"], ids[b], ids[c], ids[d], records[d]["true_label"]])
    original, extra = replay_weights(weights, y, groups)
    counts = groups.flatten().bincount(minlength=len(y))
    summary = dict(groups=len(groups), extra_draws=groups.numel(), distinct_extra=int((counts > 0).sum()),
                   distinct_neighbors=int(groups[:, 1:].unique().numel()), sha256=sha256(path),
                   class_mass=torch.bincount(y, weights=(original + extra * counts).double()).tolist())
    write_json(run / "groups.json", summary)
    print(summary, flush=True)
    return groups, original, extra, summary


def relative_loss(features):
    """Reward similarity to both same-class examples over the visually similar rival."""
    z = F.normalize(features.float(), dim=1).reshape(-1, 4, features.size(1))
    scores = (z[:, :1] * z[:, 1:]).sum(2)
    return F.relu(.15 + scores[:, 2:] - scores[:, :2]).mean()
