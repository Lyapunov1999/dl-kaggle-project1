"""Freeze the prior OOF cohort and measure current fit and crop sensitivity without test data."""

import csv
from pathlib import Path

import torch

from accuracy_data import load_data
from audit_generalization import load_series
from experiment import make_run_dir, write_json
from fast_cifar import augment_batch
from score_airbench import accuracy, predict_logits
from score_distribution import replay
from train_accuracy import read_json, sha256
from train_hard import DEFAULT_CONTROL, balance_weights


OOF = Path("runs/hard_examples/20261219T220520Z_18b94160")
RECENT = {"control": DEFAULT_CONTROL, "rarity": DEFAULT_CONTROL.parent / "rebalanced", "oof": OOF}


def read_source():
    train, val, _, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    split = read_json(OOF / "split.json")
    training, validation = replay(train, val, split, old)
    path = OOF / "training_difficulty.csv"
    if sha256(path) != read_json(OOF / "96-small/config.json")["training_difficulty_sha256"]:
        raise ValueError("Frozen OOF record changed")
    with path.open(newline="") as f:
        records = list(csv.DictReader(f))
    if ([int(r["id"]) for r in records] != split["train_ids"] or
            [int(r["true_label"]) for r in records] != training[1].tolist()):
        raise ValueError("Difficulty labels do not match the split")
    return training, validation, split, records


def hard_weights(labels, hard, mistakes, stress):
    # Same-class normalization retains balanced total loss across classes.
    raw = torch.ones(len(labels))
    raw[hard] = 2.5
    raw += 1.5 * (stress >= .25).float() + 2.0 * mistakes.float()
    return balance_weights(raw, labels, torch.arange(len(labels)))


@torch.inference_mode()
def main():
    from train_airbench import normalized

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(Path("runs/recent_hard"))
    print("Run:", run, flush=True)
    (x, y), _, split, records = read_source()
    write_json(run / "split.json", split)
    digest = sha256(run / "split.json")
    hard = torch.tensor([int(r["wrong_count"]) >= 2 for r in records])
    extreme = torch.tensor([bool(int(r["extreme"])) for r in records])
    report = {"split_sha256": digest, "cohort_sha256": sha256(OOF / "training_difficulty.csv"), "models": {}}
    votes, failures = {}, {}
    for name, root in RECENT.items():
        model, cfg = load_series(root, "96-small", digest)
        model.eval()
        votes[name] = predict_logits(model, x, cfg).argmax(1)
        ok = votes[name] == y
        # Same random views in every model; never feed a withheld image to the miner.
        torch.manual_seed(973)
        inputs = normalized(x, cfg["mean"], cfg["std"])
        misses = torch.zeros(len(x), device="cuda", dtype=torch.int32)
        for _ in range(6):
            pred = torch.cat([model(augment_batch(batch, cutout=0, translate=4)).argmax(1)
                              for batch in inputs.split(1024)])
            misses += pred != y.cuda()
        failures[name] = misses.cpu()
        report["models"][name] = {
            "sha256": sha256(root / "96-small/final.pt"), "all": accuracy(ok),
            "hard": accuracy(ok[hard]), "extreme": accuracy(ok[extreme]),
            "hard_view_accuracy": 1 - int(misses.cpu()[hard].sum()) / (6 * int(hard.sum())),
        }
        print(name, report["models"][name], flush=True)
        del model, inputs
    mistakes = (torch.stack(list(votes.values())) != y).sum(0)
    stress = torch.stack(list(failures.values())).sum(0)
    weights = hard_weights(y, hard, mistakes, stress / 18)
    report.update(miss_histogram=mistakes.bincount(minlength=4).tolist(),
                  misses_inside_hard=mistakes[hard].bincount(minlength=4).tolist(),
                  unstable=int((stress >= 5).sum()), unstable_hard=int((stress[hard] >= 5).sum()),
                  class_mass=torch.bincount(y, weights=weights.double()).tolist())
    with (run / "fit_diagnosis.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "filename", "true_label", "oof_misses", "extreme", *votes,
                         "clean_misses", "crop_misses_of_18", "weight"])
        for i, r in enumerate(records):
            writer.writerow([r["id"], r["filename"], r["true_label"], r["wrong_count"], r["extreme"],
                             *(int(v[i]) for v in votes.values()), int(mistakes[i]), int(stress[i]), float(weights[i])])
    report["diagnosis_sha256"] = sha256(run / "fit_diagnosis.csv")
    write_json(run / "baseline.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
