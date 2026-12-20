"""Post-training comparison only: vary the neighbor bank and encoder independently."""

import argparse
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from audit_generalization import load_series
from compare_accuracy import write_report
from external_shift import independent_images
from frozen_hard import DEFAULT_AUDIT, read_frozen
from mine_recent import RECENT
from predict import TestImages, cifar_pixels, read_template
from score_airbench import predict_logits
from score_distribution import check_split
from train_accuracy import read_json, sha256


def joined_scores(path, hard_ids, truth, results):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    selected = {int(r["id"]): r for r in rows if int(r["frozen_hard"])}
    if len(rows) != len(truth) or set(selected) != set(hard_ids):
        raise ValueError(f"Different cohort: {path}")
    for idx, row in enumerate(rows):
        if int(row["id"]) != idx or int(row["label"]) != truth[idx]:
            raise ValueError(f"Label alignment changed: {path}")
    arm = list(rows[0])[4]
    for key in ("control", arm):
        pred = torch.tensor([int(selected[i][key]) for i in hard_ids])
        if key in results and not torch.equal(results[key], pred):
            raise ValueError("Inconsistent shared context control")
        results[key] = pred
    return arm


def neighbor_table(features, query, labels, masks):
    """Use the same center for both banks, estimated only from common training rows."""
    center = features[masks["common"]].mean(0)
    sim = F.normalize(query - center) @ F.normalize(features - center).T
    return {key: labels[sim.masked_fill(~mask[None, :], -torch.inf).topk(20, dim=1).indices].cpu()
            for key, mask in masks.items()}


@torch.inference_mode()
def main():
    from train_airbench import normalized
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report directory")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    train, val, test, original = load_data(cache_path="outputs/accuracy_pixels.pt")
    pool_x, pool_y = (torch.cat([a, b]) for a, b in zip(train, val, strict=True))
    pool_ids = original["train_ids"] + original["val_ids"]
    control = RECENT["control"]
    source = read_json(control / "split.json")
    context = read_json(args.context / "split.json")
    for split in (source, context):
        check_split(split, original)
    old, new = set(source["train_ids"]), set(context["train_ids"])
    masks = {key: torch.tensor([i in bank for i in pool_ids], device="cuda")
             for key, bank in (("common", old & new), ("original", old), ("context", new))}
    dataset = TestImages("test_images", transform=cifar_pixels)
    positions = {key: i for i, key in enumerate(dataset.ids)}
    competition = torch.stack([dataset[positions[i]] for i, _ in read_template("sample_submission.csv")[1]])
    official, truth, _, metadata, _ = independent_images(None, torch.cat([pool_x, test[0]]), competition, "cuda")
    _, _, mask = read_frozen(DEFAULT_AUDIT / "official.csv", range(len(truth)), truth)
    ids = mask.nonzero().flatten().tolist()
    y = truth[mask]
    with (args.archive / "official_hard_28.csv").open(newline="") as f:
        previous = {int(row["id"]): row for row in csv.DictReader(f)}
    if set(previous) != set(ids) or [int(previous[i]["true_label"]) for i in ids] != y.tolist():
        raise ValueError("Old hard CSV does not match the frozen set")
    missed = torch.tensor([int(previous[i]["correct_models"]) == 0 for i in ids])
    m = torch.tensor([int(previous[i]["M"]) for i in ids])
    new_predictions, hashes = {}, {}
    for sub in ("", "style", "rare"):
        folder = args.context / sub
        if not (folder / "scores.json").exists():
            continue
        report = read_json(folder / "scores.json")
        if any(report["official_source"][k] != metadata[k] for k in
               ("retained_indices_sha256", "retained_pixels_sha256", "competition_pixels_sha256", "sha256")):
            raise ValueError("Different official source")
        arm = joined_scores(folder / "official.csv", ids, truth, new_predictions)
        for name in ("control", arm):
            hashes[name] = sha256(args.context / name / "96-small/final.pt")
            saved = report["submissions"][name]
            if (saved["checkpoint_sha256"] != hashes[name] or
                    saved["split_sha256"] != sha256(args.context / "split.json")):
                raise ValueError("Context checkpoint or split changed")
    summary = dict(common=len(old & new), exchanged=len(new-old), old_missed=int(missed.sum()),
                   scope="fixed independent diagnostics only; no training, sampler or model selection",
                   archive=sha256(args.archive / "official_hard_28.csv"), checkpoints=hashes, models={}, banks={})
    for name, pred in new_predictions.items():
        correct = pred == y
        summary["models"][name] = dict(correct=int(correct.sum()), fixed_vs_M=int((correct & (m != y)).sum()),
                                       broke_vs_M=int((~correct & (m == y)).sum()),
                                       new_hits=[i for i, keep in zip(ids, (correct & missed).tolist()) if keep])
    recovered = missed & torch.stack([p == y for p in new_predictions.values()]).any(0)
    summary["remaining"] = int((missed & ~recovered).sum())
    rows = [dict(id=i, label=int(y[j]), all_28_missed=int(missed[j]), recovered=int(recovered[j]),
                 **{f"context_{name}": int(p[j]) for name, p in new_predictions.items()})
            for j, i in enumerate(ids)]
    for name, root, path in (("original", control, control), ("context", args.context / "control", args.context)):
        model, cfg = load_series(root, "96-small", sha256(path / "split.json"))
        expected = (new_predictions["control"] if name == "context"
                    else torch.tensor([int(previous[i]["control"]) for i in ids]))
        if not torch.equal(predict_logits(model, official, cfg).argmax(1)[mask], expected):
            raise ValueError("Control replay mismatch")
        trunk = model[:-2]

        def embed(x):
            return torch.cat([trunk(normalized(b, cfg["mean"], cfg["std"])).float() for b in x.split(512)])

        tables = neighbor_table(embed(pool_x), embed(official[mask]), pool_y.cuda(), masks)
        for bank, neighbors in tables.items():
            amount = (neighbors == y[:, None]).sum(1)
            key = f"{name}_encoder_{bank}_bank"
            summary["banks"][key] = dict(no_true_neighbor=int((amount[missed] == 0).sum()),
                                         mean_true_count=float(amount[missed].float().mean()),
                                         recovered_no_true=int((amount[recovered] == 0).sum()))
            for r, n in zip(rows, amount.tolist(), strict=True):
                r[key] = n
        first = (tables["original"] == y[:, None]).any(1)
        second = (tables["context"] == y[:, None]).any(1)
        summary["banks"][name + "_bank_swap"] = dict(gained=int((missed & ~first & second).sum()),
                                                      lost=int((missed & first & ~second).sum()))
    args.output.mkdir(parents=True)
    with (args.output / "support.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(args.output / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
