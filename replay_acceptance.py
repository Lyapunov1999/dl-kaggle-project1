"""Read-only historical rank audit or one post-lock Top-1 acceptance test."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import torch

from accuracy_data import load_data
from audit_generalization import load_series
from compare_accuracy import paired_deltas
from data import CLASS_NAMES
from experiment import write_json
from finetune_mistakes import metrics
from frozen_hard import DEFAULT_AUDIT, LOCKED, read_frozen
from hard_specialist import official_data
from mistake_pool import DIGEST
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


SOURCE = Path("runs/mistake_replay/20261220T010640Z_76d5e20f")


def confusion(y, pred):
    pairs = Counter((CLASS_NAMES[a], CLASS_NAMES[b]) for a, b in zip(y.tolist(), pred.tolist()) if a != b)
    return pairs.most_common()


@torch.inference_mode()
def evaluate(folder, historical):
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    if historical:
        root = SOURCE / "replay"
        digest = read_json(SOURCE / "hard386.json")["checkpoints"]["replay"]
    else:
        lock = read_json(folder / "selection.json")
        root, digest = Path(lock["model"]), lock["sha256"]
    if sha256(root / "96-small/final.pt") != digest:
        raise ValueError("Unexpected checkpoint")
    model, cfg = load_series(root, "96-small", DIGEST)
    train, val, held, _ = load_data(cache_path="outputs/accuracy_pixels.pt")
    x, y, source = official_data(train, val, held)
    scores = predict_logits(model, x, cfg)
    controls = {}
    if not historical:
        for arm, item in lock["controls"].items():
            path = Path(item["model"])
            if sha256(path / "96-small/final.pt") != item["sha256"]:
                raise ValueError("Control checkpoint changed")
            net, other = load_series(path, "96-small", DIGEST)
            if other["training"]["steps"] != cfg["training"]["steps"] or (
                    arm == "balanced" and cfg["parent_sha256"] != other["parent_sha256"]):
                raise ValueError("Unmatched control")
            controls[arm] = predict_logits(net, x, other).argmax(1)
    _, _, hard = read_frozen(DEFAULT_AUDIT / "official.csv", range(len(y)), y)
    ids = torch.where(hard)[0].tolist()
    with (SOURCE / "hard386.csv").open(newline="") as f:
        archived = list(csv.DictReader(f))
    if [int(r["id"]) for r in archived] != ids or [int(r["truth"]) for r in archived] != y[hard].tolist():
        raise ValueError("Prior rows differ from frozen cohort")
    truth = y[hard]
    prior = torch.tensor([int(r["replay"]) for r in archived])
    if int((prior == truth).sum()) != 94:
        raise ValueError("Expected 94 correct originally")
    order = scores[hard].argsort(dim=1, descending=True, stable=True)
    pred = order[:, 0]
    if historical and not torch.equal(prior, pred):
        raise ValueError("Historical Top-1 replay mismatch")
    rank = (order == truth[:, None]).long().argmax(1) + 1
    correct = pred == truth
    before = prior == truth
    name = "history" if historical else "acceptance"
    with (folder / f"{name}.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "truth", "prior", "prediction", "true_rank", "fixed", "broken", *controls])
        writer.writerows(zip(ids, truth.tolist(), prior.tolist(), pred.tolist(), rank.tolist(),
                             (~before & correct).int().tolist(), (before & ~correct).int().tolist(),
                             *(p[hard].tolist() for p in controls.values()), strict=True))
    result = dict(checkpoint=digest, source=source, ids_sha256=LOCKED["official"][1],
                  correct=int(correct.sum()), n=len(ids), target=367, shortfall=max(0, 367-int(correct.sum())),
                  rank_counts=rank.bincount(minlength=11)[1:].tolist(), confusions=confusion(truth, pred),
                  fixes=int((correct & ~before).sum()), breaks=int((~correct & before).sum()),
                  class_errors={c: int(((truth == k) & ~correct).sum()) for k, c in enumerate(CLASS_NAMES)})
    if historical:
        for col in ("balanced", "baseline"):
            was = torch.tensor([int(r[col]) for r in archived]) == truth
            result[col] = dict(fixes=int((correct & ~was).sum()), breaks=int((~correct & was).sum()),
                               lost_pairs=confusion(truth[was], pred[was]))
    else:
        result["lock_sha256"] = sha256(folder / "selection.json")
        result["overall"] = metrics(y, scores.argmax(1))
        result["outside_hard"] = metrics(y[~hard], scores[~hard].argmax(1))
        result["controls"] = {}
        for arm, control in controls.items():
            comparison = paired_deltas({"top1": control}, {"top1": scores.argmax(1)}, y,
                                       {"hard": hard, "ordinary": ~hard})["top1"]
            result["controls"][arm] = dict(hard_correct=int((control[hard] == truth).sum()),
                                            overall=metrics(y, control), outside_hard=metrics(y[~hard], control[~hard]),
                                            paired=comparison)
    write_json(folder / f"{name}.json", result)
    print({k: result[k] for k in ("correct", "shortfall", "rank_counts", "fixes", "breaks", "class_errors")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--history", action="store_true")
    opts = parser.parse_args()
    evaluate(opts.run, opts.history)
