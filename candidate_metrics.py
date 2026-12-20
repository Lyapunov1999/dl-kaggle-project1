"""Paired Top-K metrics. Labels and cohort masks are used only after inference."""
import csv

import torch

from compare_accuracy import paired_exact_p
from data import CLASS_NAMES


def _cohort(y, rank, predictions, k, gate):
    n_classes = len(CLASS_NAMES)
    n, covered = len(y), int((rank <= k).sum())
    result = dict(n=n, covered=covered, candidate_recall=covered / n if n else None,
                  gate_count=int(gate.sum()))
    original = predictions["baseline"] == y
    counts = rank.bincount(minlength=n_classes + 1).tolist()
    for name, pred in predictions.items():
        hits = pred == y
        correct = int(hits.sum())
        fixes, breaks = int((hits & ~original).sum()), int((original & ~hits).sum())
        confusion = (y * n_classes + pred).bincount(minlength=n_classes ** 2).view(n_classes, n_classes)
        totals = confusion.sum(1).tolist()
        recall = {label: c / t if t else None
                  for label, c, t in zip(CLASS_NAMES, confusion.diag().tolist(), totals, strict=True)}
        worst = min((v for v in recall.values() if v is not None), default=None)
        hit_counts = rank[hits].bincount(minlength=n_classes + 1).tolist()
        by_rank = {str(r): dict(n=counts[r], correct=hit_counts[r],
                                rate=hit_counts[r] / counts[r] if counts[r] else None)
                   for r in range(1, n_classes + 1)}
        result[name] = dict(
            correct=correct, accuracy=correct / n if n else None,
            conditional_accuracy=correct / covered if covered else None,
            gap_pp=100 * (covered - correct) / n if n else None,
            fixes=fixes, breaks=breaks, net=fixes - breaks,
            paired_exact_p=paired_exact_p(fixes, breaks) if n else None,
            recall=recall, worst_recall=worst,
            worst_classes=[label for label, value in recall.items() if value is not None and value == worst],
            confusion=confusion.tolist(), by_rank=by_rank,
        )
    return result


@torch.no_grad()
def evaluate(ids, y, logits, scores, gate, hard, k, path, folds=None):
    """Score already locked outputs on CPU. Columns of scores follow stable baseline order.

    A true gate applies the head. A tied head score preserves the earlier candidate.
    Coverage is the Top-1 ceiling since all three methods are restricted to the
    original candidate list. Confusion rows are true classes and columns predictions.
    """
    n, c = len(ids), len(CLASS_NAMES)
    if not 2 <= k <= c or logits.shape != (n, c) or scores.shape != (n, k):
        raise ValueError("Expected ten original logits and K ordered candidate scores per ID")
    if len(set(ids)) != n or y.shape != (n,) or y.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected unique IDs and aligned class indices")
    if ((y < 0) | (y >= c)).any() or (folds is not None and folds.shape != (n,)):
        raise ValueError("Invalid labels or fold assignments")
    if gate.dtype != torch.bool or gate.shape != (n,) or (
            hard is not None and (hard.dtype != torch.bool or hard.shape != (n,))):
        raise ValueError("Expected boolean gate and optional cohort mask")
    logits, scores = logits.float(), scores.float()
    if not torch.isfinite(logits).all() or not torch.isfinite(scores).all():
        raise ValueError("Nonfinite candidate or baseline scores")
    order = logits.argsort(dim=1, descending=True, stable=True)
    candidates = order[:, :k]
    base = candidates[:, 0]
    direct = candidates.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)
    gated = torch.where(gate, direct, base)
    predictions = {"baseline": base, "direct": direct, "gated": gated}

    y = y.long()
    rank = (order == y[:, None]).long().argmax(1) + 1
    if path is not None:
        top = logits.gather(1, order[:, :2])
        margin = top[:, 0] - top[:, 1]
        columns = dict(id=list(ids), truth=y.tolist(), rank=rank.tolist(), covered=(rank <= k).int().tolist(),
                       baseline=base.tolist(), direct=direct.tolist(), gated=gated.tolist(),
                       margin=margin.tolist(), gate=gate.int().tolist())
        if hard is not None:
            columns["hard"] = hard.int().tolist()
        if folds is not None:
            columns["fold"] = folds.tolist()
        for key, values in (("candidate", candidates), ("score", scores)):
            columns.update({f"{key}_{r}": col.tolist() for r, col in enumerate(values.T, 1)})
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values(), strict=True))

    result = {"all": _cohort(y, rank, predictions, k, gate)}
    if hard is not None:
        for name, mask in (("hard", hard), ("ordinary", ~hard)):
            result[name] = _cohort(y[mask], rank[mask], {key: val[mask] for key, val in predictions.items()},
                                   k, gate[mask])
    return result
