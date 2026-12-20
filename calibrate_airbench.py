"""Fit a training-only correction of class scores; fold it into the existing linear weight."""

import argparse
import csv
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_generalization import load_series
from experiment import make_run_dir, write_json
from frozen_hard import metric
from mine_recent import OOF, read_source
from oof_distill import aligned_logits
from refine_hard import cohorts, score_training
from score_airbench import predict_logits
from train_accuracy import read_json, sha256
from train_hard import balance_weights


def switch_check(logits, y):
    """Diagnostic: test low-margin switches without access to an error flag at inference."""
    result = []
    for k, z in enumerate(logits):
        proxy = (logits[[i for i in range(len(logits)) if i != k]].argmax(2) != y).all(0)
        top = z.argsort(dim=1, descending=True, stable=True)[:, :2]
        gain = (top[:, 1] == y).long() - (top[:, 0] == y).long()
        gap = z.gather(1, top).diff(dim=1).abs().flatten()
        for threshold in (.025, .05, .1, .2, .3, .4, .5, .75, 1.):
            mask = gap <= threshold
            result.append(dict(snapshot=k, threshold=threshold, switches=int(mask.sum()),
                               net=int(gain[mask].sum()), net_proxy=int(gain[mask & proxy].sum())))
    return result


def fit_map(logits, y, factor):
    """Calibrate the last OOF snapshot; the two earlier ones define the sample weights."""
    if not math.isfinite(factor) or factor < 1 or logits.ndim != 3 or logits.shape[:2] != (3, len(y)):
        raise ValueError("Expected three aligned snapshots and a finite upweighting factor")
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid training logits")
    x = logits[-1].detach().double()
    z = x - x.mean(1, keepdim=True)
    difficult = (logits[:-1].argmax(2) != y).all(0)
    weights = balance_weights(1 + difficult.float() * (factor - 1), y, torch.arange(len(y)))
    delta = torch.zeros(x.size(1), x.size(1), dtype=x.dtype, requires_grad=True)
    scalar = torch.tensor(2., dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([delta, scalar], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        scores = scalar * z + z @ delta.T
        loss = (F.cross_entropy(scores, y, reduction="none") * weights).mean() + .005 * delta.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    scale = scalar.detach().item()
    if not math.isfinite(scale) or scale <= 0 or not torch.isfinite(delta).all():
        raise ValueError("Invalid calibration")
    # Preserve score scale. Center the input to remove dependence on the logit origin.
    identity = torch.eye(x.size(1))
    correction = delta.detach().float() / scale
    return identity + correction - correction.mean(1, keepdim=True), scale


def main():
    from train_airbench import normalized
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(args.base / "calibration")
    print("Run:", run, flush=True)
    (x, y), (vx, vy), split, records = read_source()
    digest = sha256(OOF / "split.json")
    panel = read_json(args.panel)
    if (sha256(args.base / "split.json") != digest or panel["split_sha256"] != digest
            or panel["val_ids"] != split["val_ids"]
            or sha256(args.panel) != read_json(args.panel.parent / "lock.json")["panel_sha256"]):
        raise ValueError("Incompatible partitions")
    panel_mask = (torch.tensor(list(panel["predictions"].values())) != vy).sum(0) >= 2
    if torch.tensor(split["val_ids"])[panel_mask].tolist() != panel["hard_ids"]:
        raise ValueError("Panel changed")
    scores, meta = aligned_logits(records, y, digest)
    write_json(run / "split.json", split)
    write_json(run / "switch_check.json", switch_check(scores, y))
    maps = [(k, *fit_map(scores, y, k)) for k in (1., 2., 4., 8.)]
    net, cfg = load_series(args.base, "96-small", digest)
    base = read_json(args.base / "training_scores.json")
    if base["checkpoint_sha256"] != sha256(args.base / "96-small/final.pt"):
        raise ValueError("Base weights changed")
    sources = read_json(args.base / "selection.json")["sources"]
    original = Path(next(iter(sources.values()))["run"])
    diagnosis = args.base.parent.parent / "fit_diagnosis.csv"
    if sha256(diagnosis) != read_json(original / "96-small/config.json")["refinement"]["diagnosis_sha256"]:
        raise ValueError("Changed training difficulty record")
    with diagnosis.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if ([int(r["id"]) for r in rows] != split["train_ids"] or
            [int(r["true_label"]) for r in rows] != y.tolist()):
        raise ValueError("Changed training order")
    groups = cohorts(rows)
    review = torch.stack(list(groups.values())).any(0)
    old = net[-2].weight.detach().float().clone()
    if net[-2].bias is not None:
        raise ValueError("Folding assumes a bias-free linear classifier")
    folder = run / "96-small"
    folder.mkdir()
    best, curve = None, []
    # Always keep the unmodified model as a candidate. No external data in selection.
    with torch.no_grad():
        for i, (factor, transform, scale) in enumerate([(0., torch.eye(10), 1.), *maps]):
            net[-2].weight.copy_(transform.cuda() @ old)
            correct = predict_logits(net, vx, cfg).argmax(1) == vy
            fit = predict_logits(net, x[review], cfg).argmax(1) == y[review]
            metrics = {name: metric(fit[mask[review]]) for name, mask in groups.items()}
            row = dict(epoch=i, factor=factor, validation=metric(correct),
                       development_hard=metric(correct[panel_mask]), scale=scale, **metrics)
            if i == 0 and row["validation"] != base["validation"]:
                raise ValueError("Base did not reproduce")
            curve.append(row)
            eligible = (all(v["meets_95"] for v in metrics.values()) and
                        row["validation"]["correct"] >= base["validation"]["correct"])
            key = (eligible, row["development_hard"]["correct"], row["validation"]["correct"])
            print("factor", factor, key, flush=True)
            if best is None or key > best:
                best = key
                chosen = dict(cfg, calibration=dict(parent=base["checkpoint_sha256"], **meta,
                                                     transform=transform.tolist(), factor=factor))
                torch.save(dict(model=net.state_dict(), config=chosen, epoch=i), folder / "final.pt")
                write_json(folder / "config.json", chosen)
    write_json(run / "curve.json", curve)
    if not best[0]:
        raise ValueError("No candidate met the original training requirements")
    if chosen["calibration"]["factor"] == 0.:
        print("No improvement: keep the previously scored, unmodified base.", flush=True)
        return
    pixels = normalized(x, cfg["mean"], cfg["std"])
    score_training(run, net, x, y, chosen, groups, pixels, rows, review, curve)


if __name__ == "__main__":
    main()
