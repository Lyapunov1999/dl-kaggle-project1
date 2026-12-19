"""Check which measurable appearance traits recur in out-of-fold and held-out mistakes."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from compare_accuracy import paired_deltas, write_report
from data import CLASS_NAMES
from score_distribution import replay
from train_accuracy import read_json


def visual_traits(images):
    x = images.float() / 255
    gray = x.mean(1)
    grad = F.pad(gray.diff(dim=1).abs(), (0, 0, 0, 1)) + F.pad(gray.diff(dim=2).abs(), (0, 1))
    center = grad[:, 8:24, 8:24].sum((1, 2)) / grad.sum((1, 2)).clamp_min(1e-6)
    return torch.stack((gray.mean((1, 2)), gray.std((1, 2)), grad.mean((1, 2)), center,
                        (x.amax(1) - x.amin(1)).mean((1, 2))), 1)


def profile(pair, ids, path, threshold, last_model):
    x, y = pair
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {int(r["id"]): r for r in csv.DictReader(f)}
    if set(rows) != set(ids) or any(int(rows[i]["true_label"]) != t for i, t in zip(ids, y.tolist(), strict=True)):
        raise ValueError("Image IDs or labels changed")
    difficult = torch.tensor([int(rows[i]["wrong_count"]) >= threshold for i in ids])
    traits = torch.cat([visual_traits(batch) for batch in x.split(1024)])
    groups = {}
    for col, name in enumerate(("brightness", "contrast", "edge_strength", "center_edge_share", "color_range")):
        # Compare quartiles WITHIN each class, so e.g. a dark-background effect is not a class effect.
        rank = torch.empty(len(y), dtype=torch.long)
        for k in y.unique():
            idx = torch.where(y == k)[0]
            order = traits[idx, col].argsort(stable=True)
            rank[idx[order]] = torch.arange(len(idx)) * 4 // len(idx)
        groups[name] = [{"n": int((rank == j).sum()), "errors": int(((rank == j) & difficult).sum()),
                         "rate": float(difficult[rank == j].float().mean())} for j in range(4)]
    pairs = Counter()
    for key in ids:
        r = rows[key]
        a, b = int(r["true_label"]), int(r[last_model])
        if int(r["wrong_count"]) >= threshold and a != b:
            pairs["/".join(CLASS_NAMES[j] for j in sorted([a, b]))] += 1
    return {"count": len(y), "repeated": int(difficult.sum()), "pairs": pairs.most_common(12),
            "within_class_quartiles": groups}


def independent_review(path):
    """Exclude both grouped-split baselines AND the trial from hard-group selection."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))

    def column(name):
        return torch.tensor([int(row[name]) for row in records])

    y = column("true_label")
    reviewers = ("96", "96-small", "regmixup", "flip1409", "accuracy")
    hard = sum(column(name) != y for name in reviewers) >= 3
    control, trial = column("control"), column("trial")
    groups = {"hard": hard, "rest": ~hard}
    comparison = paired_deltas({"tta": control}, {"tta": trial}, y, groups)["tta"]
    for name, mask in groups.items():
        comparison[name].update(control_correct=int(((control == y) & mask).sum()),
                                trial_correct=int(((trial == y) & mask).sum()))
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    train, val, test, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    split = read_json(args.run / "split.json")
    fitting, _ = replay(train, val, split, old)
    report = {"train_oof": profile(fitting, split["train_ids"], args.run / "training_difficulty.csv", 2, "pred18"),
              "heldout": profile(test, split["test_ids"], args.audit / "heldout.csv", 4, "mode_label")}
    for name, record in report.items():
        print(name, record["repeated"], record["pairs"])
        for trait, groups in record["within_class_quartiles"].items():
            print(trait, [round(100 * g["rate"], 2) for g in groups])
    if "trial" in read_json(args.audit / "summary.json")["runs"]:
        report["five_reviewer_check"] = {
            name: independent_review(args.audit / f"{name}.csv")
            for name in ("heldout", "official") if (args.audit / f"{name}.csv").exists()
        }
        print(report["five_reviewer_check"])
    write_report(args.run / "appearance.json", report)


if __name__ == "__main__":
    main()
