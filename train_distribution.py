"""Matched Airbench 96-small training with class-wise appearance holdouts and resampling."""

from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from audit_generalization import load_series
from experiment import make_run_dir, write_json
from train_accuracy import sha256, training_normalization


def appearance(images):
    """Coarse color, contrast-normalized layout and unsigned edges, invariant to reflection."""
    x = images.float() / 255
    gray = x.mean(1, keepdim=True)
    contrast = (gray - gray.mean((2, 3), keepdim=True)) / gray.std((2, 3), keepdim=True).clamp_min(.05)
    dx = F.pad(contrast.diff(dim=3).abs(), (0, 1, 0, 0))
    dy = F.pad(contrast.diff(dim=2).abs(), (0, 0, 0, 1))
    color = F.avg_pool2d(x, 8) - .5
    layout = F.avg_pool2d(contrast, 4)
    edges = F.avg_pool2d(torch.cat((dx, dy), 1), 4)
    return torch.cat([(part + part.flip(3)).flatten(1) * scale
                      for part, scale in ((color, 4.), (layout, 1.), (edges, 2.))], 1)


def select_clusters(sizes, target, generator):
    """Seeded subset sum: hold out complete clusters, never a fraction of one."""
    choices = {0: []}
    for i in torch.randperm(len(sizes), generator=generator).tolist():
        for n, subset in list(choices.items()):
            if n + sizes[i] <= target:
                choices.setdefault(n + sizes[i], subset + [i])
        if target in choices:
            return choices[target]
    raise ValueError("Cannot reach the requested holdout size with whole clusters")


def cluster_split(images, labels, ids, manifest, *, seed=20261219):
    # No pretrained model or previously fitted features enter the split.
    gen = torch.Generator().manual_seed(seed)
    held = torch.zeros(len(labels), dtype=torch.bool)
    groups = torch.zeros_like(labels)
    for label in range(10):
        idx = (labels == label).nonzero().flatten()
        x = torch.cat([appearance(images[b]) for b in idx.split(512)])
        centers = x[torch.randperm(len(x), generator=gen)[:64]]
        for _ in range(25):
            nearest = torch.cdist(x, centers).argmin(1)
            counts = nearest.bincount(minlength=len(centers))
            centers = torch.zeros_like(centers).index_add_(0, nearest, x) / counts.clamp_min(1)[:, None]
        chosen = select_clusters(counts.tolist(), 250, gen)
        held[idx] = torch.isin(nearest, torch.tensor(chosen))
        groups[idx] = label * 64 + nearest
    info = dict(manifest, split_policy="whole within-class appearance clusters; original seed-42 test unchanged",
                cluster_seed=seed, cluster_count_per_class=64, iterations=25)
    for name, mask in (("train", ~held), ("val", held)):
        info[name + "_ids"] = ids[mask].tolist()
        info[name + "_clusters"] = groups[mask].tolist()
        info[name + "_class_counts"] = labels[mask].bincount(minlength=10).tolist()
    if set(info["train_clusters"]) & set(info["val_clusters"]):
        raise ValueError("Cluster leakage")
    return (images[~held], labels[~held]), (images[held], labels[held]), info


def replay_indices(labels, rarity=None, *, count=620):
    """One additional copy per selected image, same number of copies in every class."""
    gen = torch.Generator().manual_seed(2051)
    chosen = []
    for label in labels.unique():
        idx = (labels == label).nonzero().flatten()
        if rarity is None:
            order = torch.randperm(len(idx), generator=gen)
        else:
            # Avoid repeatedly fitting the most extreme 2% (possible outliers).
            order = rarity[idx].argsort(descending=True, stable=True)[len(idx) // 50:]
        if len(order) < count:
            raise ValueError("Not enough distinct samples")
        chosen.append(idx[order[:count]])
    return torch.cat(chosen)


@torch.inference_mode()
def training_rarity(control, training):
    from train_airbench import normalized

    model, cfg = load_series(control, "96-small", sha256(control / "split.json"))
    backbone = model[:-2]
    x, labels = training
    f = torch.cat([backbone(normalized(batch, cfg["mean"], cfg["std"])).float()
                   for batch in x.split(512)])
    f = F.normalize(f - f.mean(0))
    rarity = torch.empty(len(labels))
    for label in labels.unique():
        idx = (labels == label).nonzero().flatten()
        features = f[idx]
        similarity = features @ features.T
        similarity.fill_diagonal_(-torch.inf)
        rarity[idx] = 1 - similarity.topk(20, dim=1).values.mean(1).cpu()
    return rarity


def main():
    from train_airbench import fit

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(Path("runs/distribution"))
    print("Run:", run, flush=True)
    train, val, test, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    del test
    ids = torch.tensor(old["train_ids"] + old["val_ids"])
    training, validation, split = cluster_split(torch.cat((train[0], val[0])), torch.cat((train[1], val[1])),
                                               ids, old)
    mean, std = training_normalization(training[0])
    for name in ("control", "rebalanced"):
        folder = run / name
        folder.mkdir()
        write_json(folder / "split.json", split)
        control = run / "control"
        rarity = None if name == "control" else training_rarity(control, training)
        extra = replay_indices(training[1], rarity)
        sample = {"policy": "uniform" if rarity is None else "lowest same-class top-20 cosine, skip bottom 2%",
                  "unique_training_count": len(training[1]), "epoch_count": len(training[1]) + len(extra),
                  "additional_ids": torch.tensor(split["train_ids"])[extra].tolist(),
                  "reference_sha256": None if rarity is None else sha256(control / "96-small/final.pt")}
        write_json(folder / "sampling.json", sample)
        expanded = tuple(torch.cat((part, part[extra])) for part in training)
        print(f"{name}: {len(expanded[1])} samples per epoch, {len(validation[1])} validation", flush=True)
        fit(folder, "96-small", expanded, validation, mean, std, 2026)


if __name__ == "__main__":
    main()
