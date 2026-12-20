"""Compare course model predictions without using competition labels."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

from audit_generalization import read_predictions
from data import CLASS_NAMES
from experiment import write_json
from frozen_hard import DEFAULT_AUDIT, HISTORY, LOCKED
from predict import read_template
from train_accuracy import read_json, sha256


def hard_overlap(roots, output):
    """Join independent hard-set errors for diagnosis, never for selecting training images."""
    combined = {}
    for i, root in enumerate(roots):
        folder = root / "independent"
        summary = read_json(folder / "summary.json")
        if (summary["official"]["hard_ids_sha256"] != LOCKED["official"][1]
                or summary["trial"]["sha256"] != sha256(root / "96-small/final.pt")):
            raise ValueError("Inconsistent hard-set record")
        with (folder / "official_hard.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        ids = {int(row["id"]) for row in rows}
        if len(ids) != len(rows) or len(ids) != LOCKED["official"][0] or (i and ids != set(combined)):
            raise ValueError("Incorrect frozen IDs")
        key = chr(ord("A") + i)
        for row in rows:
            ident = int(row["id"])
            if not i:
                combined[ident] = {k: int(row[k]) for k in ("id", "true_label", *HISTORY)}
            item = combined[ident]
            if any(item[k] != int(row[k]) for k in ("true_label", *HISTORY)):
                raise ValueError("Old votes or diagnostic labels changed")
            item[key] = int(row["trial"])
    for item in combined.values():
        guesses = [v for k, v in item.items() if k not in ("id", "true_label")]
        item["correct_models"] = guesses.count(item["true_label"])
        item["max_votes"] = max(Counter(guesses).values())
    ordered = sorted(combined.values(), key=lambda r: (r["correct_models"], -r["max_votes"], r["id"]))
    with (output / f"official_hard_{len(HISTORY)+len(roots)}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    return dict(total=len(ordered), all_wrong=sum(r["correct_models"] == 0 for r in ordered),
                unanimous_wrong=sum(r["correct_models"] == 0 and r["max_votes"] == len(guesses) for r in ordered),
                exactly_one_correct=sum(r["correct_models"] == 1 for r in ordered))


def combine(primary, other, fresh, extra=(), output=None, include_hard=False):
    _, template = read_template("sample_submission.csv")
    with (DEFAULT_AUDIT / "competition.csv").open(newline="") as file:
        source = list(csv.DictReader(file))
    rows = {int(row["id"]): row for row in source}
    if len(rows) != len(source) or set(rows) != {i for i, _ in template}:
        raise ValueError("Incorrect historical competition IDs")
    predictions = {}
    output = primary if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    roots = [primary, other, fresh, *extra]
    if len(roots) > 26 or len(set(r.resolve() for r in roots)) != len(roots):
        raise ValueError("Supply at most 26 distinct runs")
    count = len(HISTORY) + len(roots)
    for i, root in enumerate(roots):
        name = chr(ord("A") + i)
        submission = root / "independent/submission.csv"
        meta = read_json(submission.with_suffix(".csv.metadata.json"))
        if (sha256(submission) != meta["submission"]["sha256"] or
                sha256(root / "96-small/final.pt") != meta["checkpoint"]["sha256"]):
            raise ValueError("Model/submission mismatch")
        predictions[name] = read_predictions(submission, template).tolist()
    result = []
    for j, (key, literal) in enumerate(template):
        row = rows[key]
        votes = {k: int(row["trial" if k == "oof" else k]) for k in HISTORY}
        old_agree = len(set(votes.values())) == 1
        votes.update({name: pred[j] for name, pred in predictions.items()})
        counts = Counter(votes.values())
        entropy = -sum(v / count * math.log2(v / count) for v in counts.values())
        distribution = ", ".join(f"{CLASS_NAMES[k]}:{v}" for k, v in counts.most_common())
        result.append(dict(id=literal, filename=row["filename"], mode_votes=max(counts.values()),
                           vote_entropy_bits=round(entropy, 6), old_eight_unanimous=int(old_agree),
                           vote_distribution=distribution, **votes))
    result.sort(key=lambda r: (-r["vote_entropy_bits"], int(r["id"])))
    with (output / f"competition_{count}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    stats = dict(count=len(result), disagreement=sum(r["mode_votes"] < count for r in result),
                 close=sum(r["mode_votes"] <= math.ceil(count / 2) for r in result),
                 new_disagreement=sum(r["old_eight_unanimous"] and r["mode_votes"] < count for r in result),
                 changes_vs_oof={n: sum(r[n] != r["oof"] for r in result) for n in predictions},
                 runs=dict(zip(predictions, map(str, roots), strict=True)),
                 private_accuracy=None)
    if include_hard:
        stats["official_hard"] = hard_overlap(roots, output)
    write_json(output / f"competition_{count}.json", stats)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "other", "fresh"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--extra", type=Path, nargs="+", default=())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-hard", action="store_true")
    combine(**vars(parser.parse_args()))
