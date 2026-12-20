"""Training-only non-target distillation from fold checkpoints (Zhao et al., 2022)."""

import torch
from torch.nn import functional as F

from mine_recent import OOF
from train_accuracy import sha256
from train_hard import SNAPSHOTS, stratified_folds


def alternatives(logits, labels):
    """Drop the known true class, in index order, without a GPU boolean-mask sync."""
    cols = torch.arange(logits.shape[-1] - 1, device=logits.device)[None, :]
    other = cols + (cols >= labels[:, None]).long()
    return logits.float().gather(-1, other.expand(*logits.shape[:-1], -1))


def non_target_kl(logits, labels, teacher, temperature):
    log_p = F.log_softmax(alternatives(logits, labels) / temperature, dim=-1)
    return F.kl_div(log_p, teacher.detach(), reduction="none").sum(-1) * temperature**2


def aligned_logits(records, y, split_sha256):
    predicted = torch.tensor([[int(r[f"pred{e}"]) for e in SNAPSHOTS] for r in records])
    folds = stratified_folds(y)
    if (folds.tolist() != [int(r["fold"]) for r in records]
            or y.tolist() != [int(r["true_label"]) for r in records]):
        raise ValueError("OOF folds or labels changed")
    aligned = torch.empty(len(SNAPSHOTS), len(y), 10)
    fingerprints = []
    for k in range(3):
        path = OOF / f"fold{k}.pt"
        fold = torch.load(path, map_location="cpu", weights_only=True)
        idx = (folds == k).nonzero().flatten()
        logits, cfg = fold["logits"], fold["config"]
        if (not torch.equal(fold["indices"], idx) or cfg["split_sha256"] != split_sha256
                or cfg["seed"] != 2026 + k or cfg["variant"] != "96-small"
                or logits.shape != (len(SNAPSHOTS), len(idx), 10)
                or not torch.isfinite(logits).all()
                or not torch.equal(logits.argmax(2).T, predicted[idx])):
            raise ValueError(f"Invalid out-of-fold teachers: {path}")
        aligned[:, idx] = logits
        fingerprints.append(sha256(path))
    return aligned, {"teacher_sha256": fingerprints, "epochs": list(SNAPSHOTS), "items": len(y)}


def teacher_targets(records, y, split_sha256, temperature):
    logits, metadata = aligned_logits(records, y, split_sha256)
    targets = F.softmax(alternatives(logits, y) / temperature, dim=-1).mean(0)
    if not torch.allclose(targets.sum(1), torch.ones(len(y)), atol=1e-6):
        raise ValueError("Invalid non-target distributions")
    return targets, dict(metadata, temperature=temperature)


def bias_prior(logits):
    """Mean log-probability up to an additive constant, with a bounded class spread."""
    avg = logits.detach().float().mean(0)
    peak = avg.amax(1, keepdim=True)
    return (avg - peak).clamp_min(-4.)


def debiased_loss(scores, labels, prior, strength):
    """Train to overcome the frozen prediction; never add it to inference logits."""
    z = scores.float()
    ordinary = F.cross_entropy(z, labels, label_smoothing=.12, reduction="none")
    combined = F.cross_entropy(z + strength * prior.detach(), labels, label_smoothing=.12, reduction="none")
    return .5 * (ordinary + combined)


def rival_probe(reference, trial, panel_path):
    """Post-lock comparison. No scores from the probe participate in training."""
    from audit_generalization import load_series
    from compare_accuracy import write_report
    from mine_recent import read_source
    from refine_hard import rival_targets
    from score_airbench import predict_logits
    from train_accuracy import read_json

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    (x, y), (vx, vy), split, records = read_source()
    panel = read_json(panel_path)
    digest = sha256(OOF / "split.json")
    if (panel["val_ids"] != split["val_ids"] or panel["split_sha256"] != digest or
            sha256(panel_path) != read_json(panel_path.parent / "lock.json")["panel_sha256"]):
        raise ValueError("Wrong development panel")
    rival, repeated = rival_targets(records, y)
    votes = torch.tensor(list(panel["predictions"].values())).T
    counts = F.one_hot(votes, 10).sum(1)
    counts.scatter_(1, vy[:, None], 0)
    amount, alt = counts.max(1)
    masks = (
        ("training", x[repeated], y[repeated], rival[repeated]),
        ("development", vx[amount >= 2], vy[amount >= 2], alt[amount >= 2]),
    )
    report = {}
    for name, root in (("B", reference), ("trial", trial)):
        if (read_json(root / "training_scores.json")["checkpoint_sha256"] != sha256(root / "96-small/final.pt")
                or sha256(root / "split.json") != digest):
            raise ValueError("Incompatible checkpoint")
        net, cfg = load_series(root, "96-small", digest)
        report[name] = {}
        for group, images, labels, rivals in masks:
            logits = predict_logits(net, images, cfg)
            scores = logits.softmax(1)
            preds = logits.argmax(1)
            gap = scores.gather(1, labels[:, None]) - scores.gather(1, rivals[:, None])
            report[name][group] = dict(n=len(labels), correct=int((preds == labels).sum()),
                                       chose_rival=int((preds == rivals).sum()),
                                       mean_probability_gap=float(gap.mean()))
    write_report(trial / "rival_probe.json", report)
    print(report)
