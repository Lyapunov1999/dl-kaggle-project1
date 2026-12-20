"""Mix difficult training images with reliable classmates, with a matched placebo."""

import torch
from torch.nn import functional as F

from audit_generalization import load_series
from mine_recent import RECENT
from rare_context import scene_views
from train_accuracy import sha256


def training_pairs(features, labels, misses, margins, epochs, *, slots=620, neighbors=16, seed=6449):
    """Return anchors, matched donors and the *same* donors permuted within class."""
    if (len(features) != len(labels) or labels.shape != misses.shape or labels.shape != margins.shape
            or not torch.isfinite(features).all() or not torch.isfinite(margins).all()
            or min(epochs, slots, neighbors) < 1):
        raise ValueError("Invalid feature or difficulty table")
    feats = features.float().cpu()
    feats = F.normalize(feats - feats.mean(dim=0))
    rng = torch.Generator().manual_seed(seed)
    placebo_rng = torch.Generator().manual_seed(seed + 1)
    groups = []
    for label in labels.unique():
        idx = torch.where(labels == label)[0]
        order = idx[margins[idx].argsort(stable=True)]
        anchors = order[misses[order].argsort(descending=True, stable=True)[:slots]]
        bank = idx[(misses[idx] == 0) & ~torch.isin(idx, anchors)]
        if len(anchors) != slots or len(bank) < neighbors or int((misses[idx] >= 2).sum()) > slots:
            raise ValueError("Cannot cover all hard examples with disjoint, reliable classmates")
        affinity = feats[anchors] @ feats[bank].T
        candidates = bank[affinity.topk(neighbors, dim=1).indices]
        ranks = torch.randint(neighbors, (epochs, slots), generator=rng)
        near = candidates[torch.arange(slots), ranks]
        placebo = torch.stack([row[torch.randperm(slots, generator=placebo_rng)] for row in near])
        groups.append((anchors, near, placebo))
    return tuple(torch.cat(part, dim=-1) for part in zip(*groups, strict=True))


@torch.no_grad()
def build_replay(x, y, records, lock, epochs, mode):
    from train_airbench import normalized

    if mode not in ("near", "shuffled"):
        raise ValueError("Unknown matching mode")
    root = RECENT["control"]
    digest = sha256(root / "96-small/final.pt")
    if digest != lock["models"]["control"]["sha256"]:
        raise ValueError("Feature extractor changed")
    model, cfg = load_series(root, "96-small", lock["split_sha256"])
    extractor = model[:4].eval()
    pixels = normalized(x, cfg["mean"], cfg["std"])
    parts = []
    for batch in pixels.split(512):
        z = extractor(batch).float()
        parts.append(torch.cat((z.mean((2, 3)), .25 * z.amax((2, 3))), 1).cpu())
    features = torch.cat(parts)
    misses = torch.tensor([int(r["wrong_count"]) for r in records])
    margins = torch.tensor([float(r["last_margin"]) for r in records])
    anchors, near, shuffled = training_pairs(features, y, misses, margins, epochs)
    donors = near if mode == "near" else shuffled
    if not (y[donors] == y[anchors]).all() or (misses[donors] != 0).any():
        raise ValueError("Donor must be reliable and have the same label")
    f = F.normalize(features - features.mean(0))
    avg_cos = sum(float((f[anchors] * f[row]).sum(1).mean()) for row in donors) / epochs
    meta = dict(mode=mode, encoder_sha256=digest, layer="block2", neighbors=16,
                mean_cosine=avg_cos, unique_donors=int(donors.unique().numel()),
                anchor_misses=misses[anchors].bincount(minlength=4).tolist(),
                mixing_range=[.15, .40], permutation_seed=6450, mix_seed_base=7177)

    def refresh(loader, epoch):
        images = loader.images
        source = images[anchors.to(images.device)]
        partner = images[donors[epoch - 1].to(images.device)]
        mix_rng = torch.Generator(device=images.device).manual_seed(7177 + epoch)
        alpha = .15 + .25 * torch.rand((len(source), 1, 1, 1), device=images.device, generator=mix_rng)
        mixed = torch.lerp(source.float(), partner.float(), alpha).to(images.dtype)
        view_rng = torch.Generator(device=images.device).manual_seed(19310 + epoch)
        # Nudge the transformed view back toward its own pre-transform color statistics.
        view = scene_views(mixed, mixed, view_rng)
        return loader.normalize(view).contiguous(memory_format=torch.channels_last)

    return anchors.expand(epochs, -1), donors, meta, refresh
