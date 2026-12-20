"""Fresh fixed-split baseline and training-only three-fold predictions for replay."""
import csv
from pathlib import Path

import torch

from accuracy_data import load_data
from data import CLASS_NAMES
from experiment import make_run_dir, write_json
from score_distribution import replay
from train_accuracy import read_json, sha256
from train_context import fit
from train_hard import SNAPSHOTS, mine, stratified_folds


SPLIT = Path("runs/context/20261219T231745Z_004a7abe/split.json")
DIGEST = "08ae1da75c55356d4165784252094d32b3c0eebffb3cbe532afb947a9ebef966"


def dataset(run):
    if sha256(run / "split.json") != DIGEST:
        raise ValueError("Fixed split changed")
    split = read_json(run / "split.json")
    train, val, _, source = load_data(cache_path="outputs/accuracy_pixels.pt")
    training, dev = replay(train, val, split, source)
    return training, dev, split


def verify_oof(run, labels):
    folds = stratified_folds(labels)
    seen = torch.zeros_like(labels)
    predictions = torch.empty_like(labels)
    for k in range(3):
        record = torch.load(run / f"fold{k}.pt", map_location="cpu", weights_only=True)
        idx, scores = record["indices"], record["logits"]
        if (not torch.equal(idx, torch.where(folds == k)[0]) or record["config"]["split_sha256"] != DIGEST
                or scores.shape != (len(SNAPSHOTS), len(idx), 10) or not torch.isfinite(scores).all()):
            raise ValueError("Invalid OOF prediction coverage")
        seen[idx] += 1
        predictions[idx] = scores[-1].argmax(1)
    if not (seen == 1).all():
        raise ValueError("Every example must be predicted exactly once at the final snapshot")
    return predictions, folds


def main():
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(Path("runs/mistake_replay"))
    print("Run:", run, flush=True)
    (run / "split.json").write_bytes(SPLIT.read_bytes())
    training, dev, split = dataset(run)
    y = training[1]
    fit(run, "baseline", training, dev, split, torch.ones(len(y)), 2026)
    baseline = run / "baseline/96-small"
    cfg = read_json(baseline / "config.json")
    print("Fresh baseline complete. Starting three independent fold models.", flush=True)
    scores, folds = mine(training, cfg, run)
    pred, checked = verify_oof(run, y)
    if not torch.equal(pred, scores[-1].argmax(1)) or not torch.equal(checked, folds):
        raise ValueError("OOF replay failed")
    wrong = pred != y
    with (run / "oof.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "label", "fold", "prediction", "wrong"])
        writer.writerows(zip(split["train_ids"], y.tolist(), folds.tolist(), pred.tolist(),
                             wrong.int().tolist(), strict=True))
    summary = dict(baseline_sha256=sha256(baseline / "final.pt"), split_sha256=DIGEST,
                   oof_sha256=sha256(run / "oof.csv"), fold_seed=882, snapshot=SNAPSHOTS[-1],
                   fold_sha256=[sha256(run / f"fold{k}.pt") for k in range(3)],
                   mistakes=int(wrong.sum()), by_class=dict(zip(CLASS_NAMES, y[wrong].bincount(minlength=10).tolist())))
    write_json(run / "pool.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
