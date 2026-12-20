"""Fit a small, class-shared reranker on proxy mistakes, then score unmarked images."""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

from accuracy_data import load_data
from audit_generalization import load_series
from experiment import make_run_dir, write_json
from external_shift import independent_images
from frozen_hard import DEFAULT_AUDIT, LOCKED, REVIEWERS, read_frozen
from hard_views import FAMILIES, view_logits
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_distribution import replay
from train_accuracy import read_json, sha256


ROOT = Path("runs/recent_hard/20261219T222200Z_1319a2ef")
BASE = ROOT / "merge/20261219T235258Z_3dc264a8"
PANEL = ROOT / "dual_selection/20261219T234609Z_95aad4cf"


def features(views):
    """One feature vector per potential answer; shared weights for all ten classes."""
    z = views["base"]
    order = z.argsort(dim=1, descending=True, stable=True)
    rank = order.argsort(dim=1)
    top = z.gather(1, order[:, :2])
    gap = top[:, :1] - top[:, 1:]
    cols = [z - z.mean(1, keepdim=True), z.softmax(1), (rank == 0).float(), (rank == 1).float(),
            (rank == 2).float(), gap * (rank == 0), gap * (rank == 1)]
    for name in FAMILIES:
        a = views[name]
        centered = a - a.mean(2, keepdim=True)
        cols.extend([centered.mean(1), centered.std(1),
                     F.one_hot(a.argmax(2), z.shape[1]).float().mean(1)])
    return torch.stack(cols, 2)


def fit_head(x, y, penalty):
    """Regularized conditional softmax; only development examples enter this fit."""
    x = x.double()
    scale = x.std((0, 1)).clamp_min(.05)
    x = x / scale
    w = torch.zeros(x.shape[-1], dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w, y) + penalty * w.square().sum()
        loss.backward()
        return loss

    opt.step(objective)
    return (w.detach() / scale).float()


def choose(base, reranked, cutoff):
    gap = base.topk(2, 1).values.diff(dim=1).neg().flatten()
    return torch.where(gap <= cutoff, reranked.argmax(1), base.argmax(1))


def train_heads(views, y, hard, clusters):
    """Cross-fit by whole appearance cluster. Optimize hard top-1, not overall top-1."""
    x, z = features(views), views["base"]
    folds = list(GroupKFold(n_splits=5).split(x, groups=clusters))
    table = []
    for penalty in (.002, .02, .2):
        scores = torch.empty_like(z)
        for tr, va in folds:
            ii = torch.tensor(tr)
            ii = ii[hard[ii]]
            scores[va] = x[va] @ fit_head(x[ii], y[ii], penalty)
        for cutoff in [0., .25, .5, .75, 1., 1.5, 2., 2.5, 3., 4., 100.]:
            ok = choose(z, scores, cutoff) == y
            table.append(dict(penalty=penalty, cutoff=cutoff, hard=int(ok[hard].sum()), all=int(ok.sum())))
    heads = {}
    for name, floor in [("specialist", 0), ("guarded", int(.94 * len(y)))]:
        best = max((r for r in table if r["all"] >= floor), key=lambda r: (r["hard"], r["all"]))
        heads[name] = dict(**best, weights=fit_head(x[hard], y[hard], best["penalty"]).tolist())
    return heads, table


def predict(views, heads):
    """No reviewer, test ID, ground truth or membership bit at inference."""
    z, x = views["base"], features(views)
    return {k: choose(z, x @ x.new_tensor(v["weights"]), v["cutoff"]) for k, v in heads.items()}


def review_only(logits, votes):
    """Only valid if explicitly guaranteed that >=3 of 5 selectors were wrong."""
    if votes.shape != (len(logits), 5):
        raise ValueError("Expected five reviewer guesses per image")
    counts = F.one_hot(votes, logits.shape[1]).sum(1)
    return logits.masked_fill(counts >= 3, -torch.inf).argmax(1)


def evaluate(output, name, ids, y, z, predictions, review_scores=None):
    history, wrong, hard = read_frozen(DEFAULT_AUDIT / f"{name}.csv", ids, y)
    votes = torch.stack([history[k] for k in REVIEWERS], 1)
    ranks = z.argsort(dim=1, descending=True, stable=True)
    base = ranks[:, 0]
    with (BASE / "independent" / f"{name}_hard.csv").open(newline="") as f:
        original = {int(r["id"]): int(r["trial"]) for r in csv.DictReader(f)}
    idx = torch.where(hard)[0].tolist()
    if original != {ids[i]: int(base[i]) for i in idx}:
        raise ValueError("Base model failed to reproduce frozen answers")
    # The conditional rule is never used to route ordinary predictions.
    conditional = review_only(z[hard], votes[hard])
    review_scores = z if review_scores is None else review_scores
    review = review_only(review_scores[hard], votes[hard])
    rank = (ranks == y[:, None]).long().argmax(1) + 1
    report = dict(total=len(y), hard_n=len(idx), hard_digest=LOCKED[name][1],
                  rank_histogram=rank[hard].bincount(minlength=11)[1:].tolist(),
                  known_queue_only=int((conditional == y[hard]).sum()),
                  review_correct=int((review == y[hard]).sum()), blind={})
    all_predictions = dict(base=base, second=ranks[:, 1], **predictions)
    for key, pred in all_predictions.items():
        ok = pred == y
        report["blind"][key] = dict(overall=int(ok.sum()), hard=int(ok[hard].sum()),
                                    fixes=int((ok & hard & (base != y)).sum()),
                                    breaks=int((~ok & hard & (base == y)).sum()),
                                    by_errors={n: int(ok[wrong == n].sum()) for n in (3, 4, 5)})
    report["by_errors_n"] = {n: int((wrong == n).sum()) for n in (3, 4, 5)}
    with (output / f"{name}_hard.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "truth", "reviewer_errors", "rank", *all_predictions, "known_queue_only", "review"])
        for j, i in enumerate(idx):
            w.writerow([ids[i], int(y[i]), int(wrong[i]), int(rank[i]),
                        *(int(v[i]) for v in all_predictions.values()), int(conditional[j]), int(review[j])])
    return report


def official_data(train, val, held):
    images = TestImages("test_images", transform=cifar_pixels)
    _, rows = read_template("sample_submission.csv")
    validate_image_ids(images, rows)
    pos = {key: i for i, key in enumerate(images.ids)}
    comp = torch.stack([images[pos[key]] for key, _ in rows])
    x, y, _, source, _ = independent_images(None, torch.cat((train[0], val[0], held[0])), comp, "cuda")
    ref = read_json(DEFAULT_AUDIT / "summary.json")["official_source"]
    for k in ("sha256", "competition_pixels_sha256", "retained_indices_sha256", "retained_pixels_sha256"):
        if ref[k] != source[k]:
            raise ValueError("Official set changed")
    return x, y, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/hard_specialist"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark_limit = 3
    output = make_run_dir(args.output)
    print("Run:", output, flush=True)
    train, val, held, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    split = read_json(BASE / "split.json")
    _, (vx, vy) = replay(train, val, split, old)
    panel = read_json(PANEL / "panel.json")
    if (sha256(PANEL / "panel.json") != read_json(PANEL / "lock.json")["panel_sha256"]
            or panel["val_ids"] != split["val_ids"]):
        raise ValueError("Wrong development panel")
    hard = (torch.tensor(list(panel["predictions"].values())) != vy).sum(0) >= 2
    if torch.tensor(split["val_ids"])[hard].tolist() != panel["hard_ids"] or int(hard.sum()) != 120:
        raise ValueError("Unexpected proxy cohort")
    digest = sha256(BASE / "split.json")
    model, cfg = load_series(BASE, "96-small", digest)
    fingerprint = sha256(BASE / "96-small/final.pt")
    if fingerprint != read_json(BASE / "training_scores.json")["checkpoint_sha256"]:
        raise ValueError("Wrong checkpoint")
    with torch.no_grad():
        dev = view_logits(model, vx, cfg, FAMILIES)
    heads, cv = train_heads(dev, vy, hard, split["val_clusters"])
    lock = dict(checkpoint=str(BASE), sha256=fingerprint, split=digest, panel=sha256(PANEL / "panel.json"),
                dev_hard=int(hard.sum()), heads=heads, cv=cv)
    write_json(output / "lock.json", lock)
    print("Locked:", heads, flush=True)
    x, y, source = official_data(train, val, held)
    report = {"lock_sha256": sha256(output / "lock.json"), "source": source}
    for name, xx, yy, ids in [("heldout", *held, old["test_ids"]), ("official", x, y, range(len(y)))]:
        with torch.no_grad():
            views = view_logits(model, xx, cfg, FAMILIES)
            predictions = predict(views, heads)
        torch.save(dict(views=views, predictions=predictions), output / f"{name}_blind.pt")
        report[name] = evaluate(output, name, ids, yy, views["base"], predictions)
        print(name, report[name], flush=True)
    write_json(output / "scores.json", report)


if __name__ == "__main__":
    main()
