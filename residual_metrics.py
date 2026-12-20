"""Top-1 comparisons for ten-way residual scores, with no Top-K restriction."""
import numpy as np
import torch

from compare_accuracy import paired_exact_p
from data import CLASS_NAMES


def _rows(y, mask):
    if y.ndim != 1 or y.dtype != torch.long or y.device.type != "cpu":
        raise ValueError("Expected a CPU vector of long class labels")
    if ((y < 0) | (y >= len(CLASS_NAMES))).any():
        raise ValueError("Out-of-range class label")
    if mask is None:
        mask = torch.ones_like(y, dtype=torch.bool)
    if mask.dtype != torch.bool or mask.shape != y.shape or mask.device != y.device or not mask.any():
        raise ValueError("Expected an aligned nonempty boolean cohort")
    return mask


def _scores(logits, mask):
    if logits.shape != (len(mask), len(CLASS_NAMES)) or logits.device != mask.device:
        raise ValueError("Expected aligned CPU ten-class scores")
    z = logits[mask]
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite prediction")
    return z


@torch.no_grad()
def summarize(y, base_logits, logits, mask=None):
    """Measure paired outcomes. Top-K correction rates exclude originally correct rows."""
    mask = _rows(y, mask)
    target = y[mask]
    n, classes = len(target), len(CLASS_NAMES)
    base, final = (_scores(z, mask) for z in (base_logits, logits))
    # Stable sorting uses the lowest class index on ties, just like torch.argmax.
    def ranks(z):
        order = z.argsort(dim=1, descending=True, stable=True)
        return (order == target[:, None]).long().argmax(1) + 1

    rank, final_rank = ranks(base), ranks(final)
    before, now = rank == 1, final_rank == 1
    correct = int(now.sum())
    fixes, breaks = int((~before & now).sum()), int((before & ~now).sum())
    cm = torch.bincount(classes * target + final.argmax(1), minlength=classes**2).view(classes, classes)
    recall = {name: hit / total if total else None
              for name, hit, total in zip(CLASS_NAMES, cm.diag().tolist(), cm.sum(1).tolist(), strict=True)}
    worst = min(value for value in recall.values() if value is not None)
    by_rank = {}
    for r in range(1, classes + 1):
        count, hits = int((rank == r).sum()), int((now & (rank == r)).sum())
        by_rank[str(r)] = dict(n=count, correct=hits, rate=hits / count if count else None)
    topk = {}
    for k in (2, 3, 5):
        eligible = (rank > 1) & (rank <= k)
        count, hits = int(eligible.sum()), int((now & eligible).sum())
        topk[str(k)] = dict(n=count, fixes=hits, rate=hits / count if count else None,
                            coverage=int((rank <= k).sum()) / n,
                            final_coverage=int((final_rank <= k).sum()) / n)
    return dict(n=n, correct=correct, accuracy=correct / n, fixes=fixes, breaks=breaks,
                net=fixes - breaks, delta_pp=100 * (fixes - breaks) / n,
                paired_exact_p=paired_exact_p(fixes, breaks), recall=recall, worst_recall=worst,
                worst_classes=[k for k, v in recall.items() if v == worst],
                confusion=cm.tolist(), by_rank=by_rank, topk=topk)


@torch.no_grad()
def uncertainty(y, base_logits, runs, mask=None):
    """Candidate minus baseline in percentage points, paired over seeds and images.

    The percentile interval is descriptive: only a few distinct training seeds are
    observed. Sampling uses the same images across seeds, and the same seeds and
    images on both sides of each comparison.
    """
    mask = _rows(y, mask)
    target, m = y[mask], len(runs)
    references = [base_logits] * m if isinstance(base_logits, torch.Tensor) else base_logits
    if m < 2 or len(references) != m:
        raise ValueError("Need at least two matched seeds or a shared frozen reference")

    def hits(z):
        return (_scores(z, mask).argmax(1) == target).int()

    diff = torch.stack([hits(b) - hits(a) for a, b in zip(references, runs, strict=True)], dim=1).numpy()
    n = len(diff)
    seed_deltas = 100 * diff.mean(axis=0)
    # For three seeds there are at most 27 distinct paired image outcomes.
    # Resampling their multiplicities is equivalent to resampling whole rows.
    values, counts = np.unique(diff, axis=0, return_counts=True)
    replicates, seed = 10_000, 20261220
    rng = np.random.default_rng(seed)
    row_counts = rng.multinomial(n, counts / n, size=replicates)
    seed_counts = rng.multinomial(m, np.full(m, 1 / m), size=replicates)
    deltas = 100 * ((row_counts @ values) * seed_counts).sum(axis=1) / (n * m)
    return dict(n=n, seeds=m, seed_deltas_pp=seed_deltas.tolist(),
                mean_delta_pp=float(seed_deltas.mean()), sd_pp=float(seed_deltas.std(ddof=1)),
                ci95_pp=np.quantile(deltas, [.025, .975]).tolist(),
                replicates=replicates, bootstrap_seed=seed)
