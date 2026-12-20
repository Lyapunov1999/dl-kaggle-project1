"""Limit specialist decisions to ambiguous inputs. Score only after routing every row."""
import argparse
import csv
from pathlib import Path

import torch

from cross_panel import inference
from experiment import make_run_dir, write_json
from frozen_hard import DEFAULT_AUDIT, REVIEWERS, read_frozen
from hard_specialist import BASE, predict, review_only
from train_accuracy import read_json, sha256


def route(z, alternative, fraction):
    """Batch triage. Only scores determine who is sent for a second opinion."""
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid fraction")
    order = z.argsort(dim=1, descending=True, stable=True)
    gap = z.gather(1, order[:, :2]).diff(dim=1).neg().flatten()
    routed = torch.zeros_like(gap, dtype=torch.bool)
    routed[gap.argsort(stable=True)[:round(len(z) * fraction)]] = True
    return torch.where(routed, alternative, order[:, 0]), routed


def replay_blind(single, panel, name):
    a = torch.load(single / f"{name}_blind.pt", weights_only=True)
    b = torch.load(panel / f"{name}_blind.pt", weights_only=True)
    h1, h2 = read_json(single / "lock.json"), read_json(panel / "lock.json")
    if h1["sha256"] != h2["models"]["M"]["sha256"]:
        raise ValueError("Base checkpoints differ")
    z, zz = a["views"]["base"], b["scores"]
    if not torch.equal(z, zz[:, list(h2["models"]).index("M")]):
        raise ValueError("Differently ordered base scores")
    p = predict(a["views"], h1["heads"])
    q = inference(zz, h2)
    if not all(torch.equal(v, batch["predictions"][k]) for batch, answers in ((a, p), (b, q))
               for k, v in answers.items()):
        raise ValueError("Locked prediction replay failed")
    mean = zz.mean(1)
    choices = {"M": z.argmax(1), "M_second": z.argsort(dim=1, descending=True, stable=True)[:, 1],
               "M_all": p["specialist"], "M_guard": p["guarded"], "average": q["average"],
               "panel_second": q["average_second"], "panel_all": q["specialist"], "panel_guard": q["guarded"]}
    routes = {}
    for key, scores, guess in [("M", z, p["specialist"]), ("panel", mean, q["specialist"])]:
        for pct in (5, 10, 20):
            col = f"{key}_{pct}"
            choices[col], routes[col] = route(scores, guess, pct / 100)
    return choices, routes, z, mean


def statistics(y, hard, baseline, guesses, mask=None):
    ok = guesses == y
    result = dict(correct=int(ok[hard].sum()), overall=int(ok.sum()),
                  fixes=int((ok & hard & (baseline != y)).sum()),
                  breaks=int((~ok & hard & (baseline == y)).sum()))
    if mask is not None:
        result.update(routed=int(mask.sum()), routed_hard=int((mask & hard).sum()))
    return result


def report(name, out, choices, routes, z, mean):
    ids = (range(len(z)) if name == "official" else read_json(BASE / "split.json")["test_ids"])
    path = DEFAULT_AUDIT / f"{name}.csv"
    with path.open(newline="") as file:
        labels = {int(r["id"]): int(r["true_label"]) for r in csv.DictReader(file)}
    y = torch.tensor([labels[i] for i in ids])
    history, wrong, hard = read_frozen(path, ids, y)
    scores = {k: statistics(y, hard, choices["M"], v, routes.get(k)) for k, v in choices.items()}
    # Distinct evaluation protocol, explicitly assumes entry into the curated review queue.
    votes = torch.stack([history[k][hard] for k in REVIEWERS], 1)
    review = review_only(mean[hard], votes)
    original = review_only(z[hard], votes)
    idx = torch.where(hard)[0].tolist()
    counts = torch.nn.functional.one_hot(votes, 10).sum(1)
    order = mean[hard].masked_fill(counts >= 3, -torch.inf).argsort(dim=1, descending=True, stable=True)
    rank = (order == y[hard, None]).long().argmax(1) + 1
    conditional = dict(single=int((original == y[hard]).sum()), panel=int((review == y[hard]).sum()),
                       veto_possible=int((counts.amax(1) >= 3).sum()),
                       rank_histogram=rank.bincount(minlength=11)[1:].tolist())
    records = []
    for j, i in enumerate(idx):
        r = dict(id=ids[i], truth=int(y[i]), misses=int(wrong[i]), **{k: int(v[i]) for k, v in choices.items()})
        r.update(excluded=int(counts[j].argmax()) if counts[j].max() >= 3 else -1, review_M=int(original[j]),
                 review_panel=int(review[j]), review_second=int(order[j, 1]), review_third=int(order[j, 2]),
                 review_rank=int(rank[j]))
        records.append(r)
    with (out / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return dict(n=len(y), hard_n=len(idx), blind=scores, known_queue_only=conditional)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = make_run_dir(Path("runs/hard_routing"))
    print(out, flush=True)
    result = {}
    for key, root in (("single", args.single), ("panel", args.panel)):
        scores = read_json(root / "scores.json")
        if sha256(root / "lock.json") not in (scores.get("lock_sha256"), scores.get("lock")):
            raise ValueError("Changed lock")
        if scores["source"]["retained_pixels_sha256"] != read_json(DEFAULT_AUDIT / "summary.json")["official_source"]["retained_pixels_sha256"]:
            raise ValueError("Different official images")
        result[key] = str(root)
    for name in ("heldout", "official"):
        choices, routes, z, mean = replay_blind(args.single, args.panel, name)
        torch.save(choices, out / f"{name}_blind.pt")
        result[name] = report(name, out, choices, routes, z, mean)
        print(name, result[name], flush=True)
    write_json(out / "results.json", result)


if __name__ == "__main__":
    main()
