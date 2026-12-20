"""Research only: transfer hard-case reranking across disjoint panels of classifiers."""
from itertools import combinations
from math import comb
from pathlib import Path

import torch
import torch.nn.functional as F

from accuracy_data import load_data
from audit_generalization import load_series
from experiment import make_run_dir, write_json
from frozen_hard import DEFAULT_AUDIT, REVIEWERS
from hard_specialist import BASE, PANEL, ROOT, choose, evaluate, fit_head, official_data
from mine_recent import RECENT
from score_airbench import predict_logits
from score_distribution import replay
from train_accuracy import read_json, sha256


PANELS = comb(8, 3)


def partitions():
    for experts in combinations(range(8), 3):
        yield list(experts), sorted(set(range(8)) - set(experts))


def inputs(z):
    """N x three unseen experts x classes; no labels, row IDs or selector votes."""
    mean = z.mean(1)
    rank = mean.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    gap = mean.topk(2, 1).values.diff(dim=1).neg()
    votes = F.one_hot(z.argmax(2), mean.shape[1]).float().mean(1)
    p = z.softmax(2)
    return torch.stack([mean, z.std(1), z.amax(1), z.amin(1), votes, p.mean(1), p.std(1),
                        (rank == 0).float(), (rank == 1).float(), (rank == 2).float(),
                        gap * (rank == 0), gap * (rank == 1)], dim=2)


def examples(z, y):
    examples_x, examples_y, counts = [], [], []
    for experts, selectors in partitions():
        hard = (z[:, selectors].argmax(2) != y[:, None]).sum(1) >= 3
        counts.append(hard)
        if not hard.any():
            continue
        examples_x.append(inputs(z[hard][:, experts]))
        examples_y.append(y[hard])
    if not examples_x:
        raise ValueError("No development mistakes for cross-panel training")
    return torch.cat(examples_x), torch.cat(examples_y), torch.stack(counts).sum(0)


def rerank(z, weights):
    scores = sum(inputs(z[:, team]) @ weights for team, _ in partitions())
    return scores / PANELS


def fit(dev, y):
    x, t, frequency = examples(dev, y)
    weights = fit_head(x, t, .02)
    specialist = rerank(dev, weights)
    mean = dev.mean(1)
    order = mean.argsort(dim=1, descending=True, stable=True)
    # Keep an alternate, less aggressive operating point for unscreened inputs.
    options = []
    for gap in [-1., .25, .5, .75, 1., 1.5, 2., 2.5, 3., 4.]:
        hits = choose(mean, specialist, gap) == y
        options.append(dict(cutoff=gap, proxy_hits=int(frequency[hits].sum()), correct=int(hits.sum())))
    selected = max((r for r in options if r["correct"] >= .94 * len(y)),
                   key=lambda r: (r["proxy_hits"], r["correct"]))
    return dict(weights=weights.tolist(), penalty=.02, panels=PANELS, occurrences=len(t),
                distinct_images=int((frequency > 0).sum()), candidates=options, guarded=selected,
                natural_correct=int((order[:, 0] == y).sum()))


def inference(z, head):
    mean = z.mean(1)
    scores = rerank(z, z.new_tensor(head["weights"]))
    order = mean.argsort(dim=1, descending=True, stable=True)
    return dict(average=order[:, 0], average_second=order[:, 1], specialist=scores.argmax(1),
                guarded=choose(mean, scores, head["guarded"]["cutoff"]))


def panel():
    paths = read_json(ROOT / "merge/20261220T004034Z_ce51c36f/competition_28.json")["runs"]
    roots = {**RECENT, **{k: Path(paths[k]) for k in "MCONS"}}
    prior = read_json(DEFAULT_AUDIT / "summary.json")["runs"]
    excluded = {prior[k]["sha256"] for k in REVIEWERS}
    hashes = read_json(PANEL / "panel.json")["reviewer_hashes"]
    for k, root in roots.items():
        digest = sha256(root / "96-small/final.pt")
        expected = hashes[k] if k in RECENT else read_json(root / "training_scores.json")["checkpoint_sha256"]
        if (digest in excluded or digest != expected or sha256(root / "split.json") != sha256(BASE / "split.json")):
            raise ValueError("Mismatched checkpoint, split or overlap with original reviewers")
        excluded.add(digest)
    return roots


@torch.no_grad()
def collect(roots, batches):
    result = [[] for _ in batches]
    for key, root in roots.items():
        model, cfg = load_series(root, "96-small", sha256(BASE / "split.json"))
        for values, images in zip(result, batches, strict=True):
            values.append(predict_logits(model, images, cfg))
        print("Scored", key, flush=True)
    return [torch.stack(values, 1) for values in result]


def main():
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark_limit = 3
    out = make_run_dir(Path("runs/cross_panel"))
    print("Run:", out, flush=True)
    roots = panel()
    train, val, held, old = load_data(cache_path="outputs/accuracy_pixels.pt")
    _, (vx, vy) = replay(train, val, read_json(BASE / "split.json"), old)
    dev, = collect(roots, [vx])
    head = fit(dev, vy)
    head["models"] = {k: dict(path=str(root), sha256=sha256(root / "96-small/final.pt"))
                      for k, root in roots.items()}
    write_json(out / "lock.json", head)
    print("Lock:", head["occurrences"], head["distinct_images"], head["guarded"], flush=True)
    x, y, source = official_data(train, val, held)
    zh, zo = collect(roots, [held[0], x])
    result = dict(lock=sha256(out / "lock.json"), source=source)
    for name, z, ids, truth in [("heldout", zh, old["test_ids"], held[1]), ("official", zo, range(len(y)), y)]:
        pred = inference(z, head)
        torch.save(dict(scores=z, predictions=pred), out / f"{name}_blind.pt")
        result[name] = evaluate(out, name, ids, truth, z[:, list(roots).index("M")], pred, z.mean(1))
        print(name, result[name], flush=True)
    write_json(out / "scores.json", result)


if __name__ == "__main__":
    main()
