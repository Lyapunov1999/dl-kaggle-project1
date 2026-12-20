"""Is coarse border appearance associated with repeated out-of-fold errors?"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import torch

from accuracy_data import load_data
from data import CLASS_NAMES
from experiment import write_json
from score_distribution import replay
from train_accuracy import read_json, sha256
from train_distribution import replay_indices
from train_hard import balance_weights, stratified_folds


def border_features(images):
    """Summarize 4-pixel strips, not the central 24x24. No object masks assumed."""
    x = images.float() / 255
    top, bottom = x[:, :, :4], x[:, :, -4:]
    sides = x[:, :, 4:-4].transpose(2, 3)
    left, right = sides[:, :, :4], sides[:, :, -4:]

    def stats(strip):
        color = strip.mean((2, 3))
        gray = strip.mean(1)
        texture = gray.diff(dim=2).abs().mean((1, 2))
        return torch.cat([color, strip.std((2, 3)), texture[:, None],
                          color[:, :2] - color[:, 1:]], dim=1)

    return torch.cat([stats(top), stats(bottom), (stats(left) + stats(right)) / 2], 1)


def features(x):
    return torch.cat([border_features(batch) for batch in x.split(1024)])


def border_scores(x, y, folds):
    """Use each image's unseen-fold probability, not a score fitted on itself."""
    from sklearn.ensemble import ExtraTreesClassifier

    z = features(x).numpy()
    prob = torch.empty(len(y), len(CLASS_NAMES))
    for k in folds.unique().tolist():
        valid = (folds == k).numpy()
        clf = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=12, random_state=152 + k, n_jobs=4)
        clf.fit(z[~valid], y.numpy()[~valid])
        prob[valid] = torch.tensor(clf.predict_proba(z[valid]), dtype=torch.float32)
    return prob


def class_bins(prob, y):
    """Deciles within each true class, ascending from least typical."""
    bins = torch.empty_like(y)
    for k in y.unique():
        idx = torch.where(y == k)[0]
        order = prob[idx, k].argsort(stable=True)
        bins[idx[order]] = torch.arange(len(idx)) * 10 // len(idx)
    return bins


def diagnose(history, output):
    train, val, _, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    split = read_json(history / "split.json")
    (x, y), _ = replay(train, val, split, old)
    path = history / "training_difficulty.csv"
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    def column(name):
        return torch.tensor([int(row[name]) for row in rows])

    if column("id").tolist() != split["train_ids"] or not torch.equal(column("true_label"), y):
        raise ValueError("Historical training IDs or labels changed")
    preds = torch.stack([column(f"pred{epoch}") for epoch in (12, 15, 18)])
    if not torch.equal((preds != y).sum(0), column("wrong_count")):
        raise ValueError("Inconsistent snapshot errors")
    repeated = column("wrong_count") >= 2
    stable = (preds == preds[0]).all(0) & repeated
    prob = border_scores(x, y, column("fold"))
    bins = class_bins(prob, y)
    border_pred = prob.argmax(1)

    def detail(mask):
        return dict(n=int(mask.sum()), repeated=int(repeated[mask].sum()),
                    same_mistake=int(stable[mask].sum()), border_correct=int((border_pred[mask] == y[mask]).sum()))

    report = dict(source=str(history), difficulty_sha256=sha256(path), overall=detail(y >= 0),
                  by_decile=[detail(bins == i) for i in range(10)], by_class={})
    for k, name in enumerate(CLASS_NAMES):
        mask = y == k
        report["by_class"][name] = dict(**detail(mask), bottom20=detail(mask & (bins < 2)),
                                        top20=detail(mask & (bins >= 8)))
    pairs = Counter((CLASS_NAMES[a], CLASS_NAMES[b]) for a, b in zip(y[stable].tolist(), preds[0, stable].tolist()))
    report["stable_confusions"] = pairs.most_common()
    write_json(output / "diagnosis.json", report)
    with (output / "border_oof.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "label", "border_guess", "decile", "wrong_count", "same_wrong", "pred18"])
        writer.writerows(zip(split["train_ids"], y.tolist(), border_pred.tolist(), bins.tolist(),
                             column("wrong_count").tolist(), stable.int().tolist(), preds[-1].tolist(), strict=True))
    print(report["overall"], report["by_decile"], flush=True)


def context_weights(bins, labels, draw):
    # Emphasize counterexamples to typical context, not the network's largest losses.
    raw = torch.ones_like(labels, dtype=torch.float32)
    raw[bins < 3] = 1.3
    raw[bins == 0] = 1.65
    # Accumulate ~5k fractional terms per class in double before casting for GPU loss.
    weights = balance_weights(raw.double(), labels, draw).float()
    mass = torch.bincount(labels[draw], weights=weights[draw].double())
    if not torch.allclose(mass, labels[draw].bincount().double(), atol=.02, rtol=0):
        raise ValueError("Class mass changed")
    return raw, weights


def training_weights(run, training, split):
    x, y = training
    folds = stratified_folds(y, seed=2309)
    prob = border_scores(x, y, folds)
    bins = class_bins(prob, y)
    draw = torch.cat((torch.arange(len(y)), replay_indices(y)))
    raw, weights = context_weights(bins, y, draw)
    with (run / "weights.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "label", "fold", "border_guess", "p_true", "decile", "raw", "weight", "draws"])
        writer.writerows(zip(split["train_ids"], y.tolist(), folds.tolist(), prob.argmax(1).tolist(),
                             prob[torch.arange(len(y)), y].tolist(), bins.tolist(), raw.tolist(),
                             weights.tolist(), draw.bincount().tolist(), strict=True))
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("runs/hard_examples/20261219T220520Z_18b94160"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    diagnose(args.history, args.output)
