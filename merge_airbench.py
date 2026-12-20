"""Average same-parent 96-small parameters and recalibrate BN from the fitting split."""

import argparse
import csv
import math
from pathlib import Path

import torch
from torch import nn

from audit_generalization import load_series
from experiment import make_run_dir, write_json
from frozen_hard import metric
from mine_recent import read_source, RECENT
from refine_hard import cohorts, score_training
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


def average_delta(parent, members, scale=1.):
    """FP32 mean of parameter deltas. Buffers are intentionally not part of this operation."""
    if not members or not math.isfinite(scale):
        raise ValueError("Expected model parameters and finite scale")
    if any(set(state) != set(parent) for state in members):
        raise ValueError("Incompatible parameter names")
    result = {}
    for key, ref in parent.items():
        if any(state[key].shape != ref.shape for state in members):
            raise ValueError(f"Parameter shape mismatch: {key}")
        mean = torch.stack([state[key].float() - ref.float() for state in members]).mean(0)
        result[key] = ref.float() + scale * mean
    return result


@torch.no_grad()
def recalibrate(model, pixels, order, batch_size=500):
    if not len(order) or len(order) % batch_size:
        raise ValueError("Use nonempty equal-size BN batches")
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    old = [m.momentum for m in norms]
    model.eval()
    try:
        for m in norms:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        for idx in order.split(batch_size):
            model(pixels[idx].contiguous(memory_format=torch.channels_last))
    finally:
        for m, value in zip(norms, old, strict=True):
            m.momentum = value
        model.eval()


def clone_parameters(net):
    return {key: p.detach().clone() for key, p in net.named_parameters()}


@torch.no_grad()
def main():
    from train_airbench import normalized

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Existing recent_hard root")
    parser.add_argument("--panel", type=Path, required=True, help="Dual-selection development panel")
    parser.add_argument("--members", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    out = make_run_dir(args.run / "merge")
    print("Run:", out, flush=True)
    (x, y), (vx, vy), split, _ = read_source()
    write_json(out / "split.json", split)
    digest = sha256(out / "split.json")
    panel = read_json(args.panel)
    if (sha256(args.panel) != read_json(args.panel.parent / "lock.json")["panel_sha256"]
            or panel["split_sha256"] != digest or panel["val_ids"] != split["val_ids"]):
        raise ValueError("Development panel changed")
    dev_hard = (torch.tensor(list(panel["predictions"].values())) != vy).sum(0) >= 2
    if torch.tensor(split["val_ids"])[dev_hard].tolist() != panel["hard_ids"] or int(dev_hard.sum()) != 120:
        raise ValueError("Panel labels or IDs do not match")
    diagnosis = args.run / "fit_diagnosis.csv"
    if sha256(diagnosis) != read_json(args.run / "baseline.json")["diagnosis_sha256"]:
        raise ValueError("Training weights changed")
    with diagnosis.open(newline="") as f:
        records = list(csv.DictReader(f))
    if [int(r["id"]) for r in records] != split["train_ids"]:
        raise ValueError("Training IDs changed")
    groups = cohorts(records)
    review = torch.stack(list(groups.values())).any(0)
    model, cfg = load_series(RECENT["control"], "96-small", digest)
    parent_sha = sha256(RECENT["control"] / "96-small/final.pt")
    parent = clone_parameters(model)
    pixels = normalized(x, cfg["mean"], cfg["std"])
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(4701)).cuda()
    members, provenance = {}, {}
    for root in args.members:
        net, settings = load_series(root, "96-small", digest)
        fingerprint = sha256(root / "96-small/final.pt")
        refinement = settings["refinement"]
        fit = read_json(root / "training_scores.json")
        if (refinement["parent_sha256"] != parent_sha or fingerprint in members
                or fingerprint != fit["checkpoint_sha256"] or sha256(root / "split.json") != digest
                or refinement["diagnosis_sha256"] != sha256(diagnosis)
                or any(cfg[k] != settings[k] for k in ("mean", "std", "widths", "parameters"))
                or any(not torch.equal(p, parent[k]) for k, p in net.named_parameters() if not p.requires_grad)):
            raise ValueError(f"Incompatible member: {root}")
        members[fingerprint] = clone_parameters(net)
        provenance[fingerprint] = dict(run=str(root), validation=fit["validation"]["correct"])
    del net
    candidates = []
    best = None
    folder = out / "96-small"
    folder.mkdir()

    def examine(keys, scale, tag):
        nonlocal best
        merged = average_delta(parent, [members[k] for k in keys], scale)
        for key, p in model.named_parameters():
            p.copy_(merged[key])
        recalibrate(model, pixels, order)
        hits = predict_logits(model, x[review], cfg).argmax(1) == y[review]
        fit = {k: metric(hits[m[review]]) for k, m in groups.items()}
        val = predict_logits(model, vx, cfg).argmax(1) == vy
        row = dict(epoch=len(candidates) + 1, tag=tag, members=keys, scale=scale, validation=metric(val),
                   development_hard=metric(val[dev_hard]), **fit)
        candidates.append(row)
        score = (all(s["meets_95"] for s in fit.values()), int(val.sum()), int(val[dev_hard].sum()))
        if best is None or score > best:
            best = score
            config = dict(cfg, merge=dict(parent=parent_sha, bn_seed=4701, bn_batch=500,
                                         members=keys, scale=scale, tag=tag))
            torch.save(dict(model=model.state_dict(), config=config, epoch=row["epoch"]), folder / "final.pt")
            write_json(folder / "config.json", config)
        write_json(out / "selection.json", dict(sources=provenance, candidates=candidates))
        print(tag, len(keys), score, flush=True)

    keys = sorted(members, key=lambda k: -provenance[k]["validation"])
    if len(keys) == 1:
        examine(keys, 1., "bn_only")
    for subset in ([keys, keys[:5]] if len(keys) > 5 else [keys] if len(keys) > 1 else []):
        examine(subset, 1., "uniform")
        # Interpolating siblings may shrink update magnitude. Restore the RMS distance
        # to their common parent without looking at any evaluation labels.
        delta = average_delta(parent, [members[k] for k in subset])
        def dist(state):
            return sum((state[n].float() - p.float()).square().sum() for n, p in parent.items())
        amount = (sum(dist(members[k]) for k in subset) / len(subset) / dist(delta).clamp_min(1e-12)).sqrt()
        examine(subset, min(2., float(amount)), "matched_distance")
    chosen = read_json(folder / "config.json")
    score_training(out, model, x, y, chosen, groups, pixels, records, review, candidates)


if __name__ == "__main__":
    main()
