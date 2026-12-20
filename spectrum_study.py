"""Test for agreement between persistent OOF mistakes and phase-blind texture cues."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data import CLASS_NAMES
from experiment import write_json
from mine_recent import OOF, read_source
from train_accuracy import sha256
from train_hard import stratified_folds


def amplitudes(images):
    """Drop each channel's mean and scale; no phase, brightness or absolute contrast."""
    x = images.float()
    x = (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True).clamp_min(1e-6)
    a = torch.fft.rfft2(x, norm="ortho").abs()
    a[:, :, 0, 0] = 0
    # Average over the signs of the vertical frequencies for reflection invariance.
    return torch.log1p(.5 * (a[:, :, :17] + a[:, :, torch.arange(0, -17, -1)])).flatten(1)


def crossfit(features, y, folds):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    scores = np.empty((len(y), len(CLASS_NAMES)))
    with threadpool_limits(limits=4):
        for k in range(3):
            mask = folds == k
            scaler = StandardScaler().fit(features[~mask])
            clf = RidgeClassifier(alpha=1000., solver="cholesky")
            clf.fit(scaler.transform(features[~mask]), y[~mask])
            scores[mask] = clf.decision_function(scaler.transform(features[mask]))
    return scores


def diagnose(scores, y, folds, pred):
    repeated = (pred != y[:, None]).sum(1) >= 2
    stable = repeated & (pred == pred[:, :1]).all(1)
    valid = scores[np.arange(len(y)), y]
    ranks = np.zeros(len(y), dtype=int)
    for c in range(10):
        idx = np.flatnonzero(y == c)
        order = np.argsort(valid[idx], kind="stable")
        ranks[idx[order]] = np.arange(len(idx)) * 5 // len(idx)
    # Exclude the correct answer, then test whether the top remaining candidate
    # matches the CNN's specific rival more often than class pair frequencies imply.
    alternatives = scores.copy()
    alternatives[np.arange(len(y)), y] = -np.inf
    best = alternatives.argmax(1)
    rng = np.random.default_rng(2401)
    null = np.zeros(2000, dtype=int)
    observed = []
    for k in range(3):
        subset = stable & (folds == k)
        observed.append(int((best[subset] == pred[subset, 0]).sum()))
        for c in range(10):
            mask = subset & (y == c)
            guess = best[mask]
            randomly_paired = rng.permuted(np.broadcast_to(guess, (len(null), len(guess))), axis=1)
            null += (randomly_paired == pred[mask, 0]).sum(1)
    return dict(correct=int((scores.argmax(1) == y).sum()), stable_count=int(stable.sum()),
                rival_hits=sum(observed), rival_hits_by_fold=observed, shuffled_mean=float(null.mean()),
                shuffled_95_range=np.quantile(null, [.025, .975]).tolist(),
                permutation_p=float((1 + (null >= sum(observed)).sum()) / (1 + len(null))),
                by_class_quintile=[dict(n=int((ranks == i).sum()), repeated=int(repeated[ranks == i].sum()),
                                        stable=int(stable[ranks == i].sum())) for i in range(5)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".json":
        parser.error("Provide a new JSON output path")
    torch.set_num_threads(6)
    (images, labels), _, _, rows = read_source()
    folds = stratified_folds(labels).numpy()
    if folds.tolist() != [int(r["fold"]) for r in rows]:
        raise ValueError("OOF fold mismatch")
    y = labels.numpy()
    pred = np.array([[int(r[f"pred{epoch}"]) for epoch in (12, 15, 18)] for r in rows])
    report = {"source": sha256(OOF / "training_difficulty.csv"), "count": len(labels)}
    for name, fn in [("amplitude", amplitudes),
                     ("rgb_moments", lambda x: torch.cat((x.float().mean((2, 3)), x.float().std((2, 3))), 1))]:
        z = torch.cat([fn(batch) for batch in images.split(512)]).numpy()
        report[name] = diagnose(crossfit(z, y, folds), y, folds, pred)
        print(name, report[name], flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
