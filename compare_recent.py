"""Compare three new submissions with eight archived predictions without competition labels."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

from audit_generalization import read_predictions
from data import CLASS_NAMES
from experiment import write_json
from frozen_hard import DEFAULT_AUDIT, HISTORY
from predict import read_template
from train_accuracy import read_json, sha256


def combine(primary, other, fresh):
    _, template = read_template("sample_submission.csv")
    with (DEFAULT_AUDIT / "competition.csv").open(newline="") as file:
        source = list(csv.DictReader(file))
    rows = {int(row["id"]): row for row in source}
    if len(rows) != len(source) or set(rows) != {i for i, _ in template}:
        raise ValueError("Incorrect historical competition IDs")
    predictions = {}
    for name, root in zip("ABC", [primary, other, fresh], strict=True):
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
        entropy = -sum(v / 11 * math.log2(v / 11) for v in counts.values())
        distribution = ", ".join(f"{CLASS_NAMES[k]}:{v}" for k, v in counts.most_common())
        result.append(dict(id=literal, filename=row["filename"], mode_votes=max(counts.values()),
                           vote_entropy_bits=round(entropy, 6), old_eight_unanimous=int(old_agree),
                           vote_distribution=distribution, **votes))
    result.sort(key=lambda r: (-r["vote_entropy_bits"], int(r["id"])))
    with (primary / "competition_11.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    stats = dict(count=len(result), disagreement=sum(r["mode_votes"] < 11 for r in result),
                 close=sum(r["mode_votes"] <= 6 for r in result),
                 new_disagreement=sum(r["old_eight_unanimous"] and r["mode_votes"] < 11 for r in result),
                 changes_vs_oof={n: sum(r[n] != r["oof"] for r in result) for n in predictions},
                 private_accuracy=None)
    write_json(primary / "competition_11.json", stats)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "other", "fresh"):
        parser.add_argument("--" + name, type=Path, required=True)
    combine(**vars(parser.parse_args()))
