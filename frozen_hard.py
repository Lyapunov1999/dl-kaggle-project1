"""Score a locked 96-small run on the pre-existing five-reviewer hard groups.

Historical top-1 predictions are read in image-ID order from the previous audit,
not recomputed. No test labels or image IDs enter fitting or candidate inference.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from audit_generalization import read_predictions
from compare_accuracy import paired_deltas, write_report
from data import CLASS_NAMES
from external_shift import independent_images
from hard_audit import score_checkpoint
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_airbench import accuracy, export_submission
from train_accuracy import read_json, sha256


DEFAULT_AUDIT = Path("runs/hard_examples/20261219T220520Z_18b94160/audit")
REVIEWERS = ("96", "96-small", "regmixup", "flip1409", "accuracy")
HISTORY = (*REVIEWERS, "control", "rebalanced", "oof")
# SHA-256 of sorted integer IDs joined with commas. These are the five-reviewer
# groups, NOT the different, coincidentally same-size seven-model holdout group.
LOCKED = {
    "heldout": (85, "18209a96aedab9c7ddde6f6f86ed523d0b3dff6511f6c45a608c7f678a1ee6fc"),
    "official": (386, "ba806e9f8f4d55e25e18159b4dc32690ae43cf7fac2fccd2ecf5f13480f993fa"),
}


def read_frozen(path, ids, y):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    indexed = {int(row["id"]): row for row in rows}
    if len(rows) != len(indexed) or set(indexed) != set(ids):
        raise ValueError(f"Duplicate, missing or unexpected IDs: {path}")

    def column(key):
        return torch.tensor([int(indexed[i][key]) for i in ids])

    if not torch.equal(column("true_label"), y):
        raise ValueError(f"Audit labels no longer align with source data: {path}")
    history = {key: column("trial" if key == "oof" else key) for key in HISTORY}
    wrong = torch.stack([history[name] != y for name in REVIEWERS]).sum(0)
    hard = wrong >= 3
    keys = sorted(i for i, member in zip(ids, hard.tolist(), strict=True) if member)
    digest = hashlib.sha256(",".join(map(str, keys)).encode("ascii")).hexdigest()
    if (len(keys), digest) != LOCKED[path.stem]:
        raise ValueError(f"Frozen hard cohort changed: {path}")
    return history, wrong, hard


def vote_metrics(history, y):
    labels = torch.stack(list(history.values()))
    votes = F.one_hot(labels, len(CLASS_NAMES)).sum(0)
    order = votes.argsort(dim=1, descending=True, stable=True)
    top, second = order[:, 0], order[:, 1]
    second = second.masked_fill(votes.gather(1, second[:, None]).squeeze(1) == 0, -1)
    return top, second, (labels == y).any(0)


def metric(hits):
    result = accuracy(hits)
    needed = (95 * len(hits) + 99) // 100
    result.update(required_for_95=needed, shortfall=max(0, needed - result["correct"]),
                  meets_95=result["correct"] >= needed)
    return result


def report_split(directory, output, name, ids, y, logits):
    path = directory / f"{name}.csv"
    history, wrong, hard = read_frozen(path, ids, y)
    first, second, oracle = vote_metrics(history, y)
    ordered = logits.argsort(dim=1, descending=True, stable=True)
    trial, runner_up = ordered[:, 0], ordered[:, 1]
    groups = {"overall": torch.ones_like(hard), "hard": hard, "rest": ~hard}
    outcomes = {model: pred == y for model, pred in history.items()}
    outcomes.update(
        trial=trial == y,
        trial_top2=(trial == y) | (runner_up == y),
        historical_plurality=first == y,
        historical_vote_top2=(first == y) | (second == y),
        historical_oracle=oracle,
        oracle_with_trial=oracle | (trial == y),
    )
    scores = {model: {group: metric(hits[mask]) for group, mask in groups.items()}
              for model, hits in outcomes.items()}
    paired = {model: paired_deltas({"tta": pred}, {"tta": trial}, y, groups)["tta"]
              for model, pred in history.items()}
    with (output / f"{name}_hard.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", "reviewer_errors", *HISTORY, "trial", "trial_second",
                         "vote_first", "vote_second", "any_historical_correct", "trial_correct"])
        for i in hard.nonzero().flatten().tolist():
            writer.writerow([ids[i], int(y[i]), int(wrong[i]), *(int(pred[i]) for pred in history.values()),
                             int(trial[i]), int(runner_up[i]), int(first[i]), int(second[i]) if second[i] >= 0 else "",
                             int(oracle[i]), int(trial[i] == y[i])])
    print(name, scores["trial"], "8-model hard oracle:", scores["historical_oracle"]["hard"], flush=True)
    return {"audit_sha256": sha256(path), "hard_ids_sha256": LOCKED[name][1],
            "models": scores, "trial_vs": paired}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose a new or empty output directory")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    audit = read_json(args.audit / "summary.json")
    if audit["class_names"] != list(CLASS_NAMES) or audit["tta"] != 2:
        raise ValueError("Historical label order or inference policy changed")
    if sha256(args.trial / "split.json") != audit["runs"]["trial"]["split_sha256"]:
        raise ValueError("Trial must reuse the frozen grouped split")
    train, val, (held_x, held_y), manifest = load_data(cache_path="outputs/accuracy_pixels.pt")
    template = Path("sample_submission.csv")
    columns, rows = read_template(template)
    images = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(images, rows)
    positions = {key: i for i, key in enumerate(images.ids)}
    comp_x = torch.stack([images[positions[i]] for i, _ in rows])
    official_x, official_y, _, source, _ = independent_images(
        None, torch.cat((train[0], val[0], held_x)), comp_x, "cuda")
    for field in ("sha256", "retained_indices_sha256", "retained_pixels_sha256", "competition_pixels_sha256"):
        if source[field] != audit["official_source"][field]:
            raise ValueError(f"Official filtering no longer matches the frozen audit: {field}")
    del train, val
    (held, official, comp), info = score_checkpoint(args.trial, "96-small", manifest,
                                                    [held_x, official_x, comp_x])
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "trial": info, "reviewers": REVIEWERS, "historical_models": HISTORY, "tta": 2,
        "definition": "At least 3 of 5 reviewers wrong. Official IDs index the deduplicated test set.",
        "diagnostics": "Plurality ties favor lower IDs. Top-2 votes require nonzero support. "
                       "Oracles select a correct top-1 guess if available, not deployable scores.",
        "official_source": source, "kaggle_private_accuracy": None,
        "heldout": report_split(args.audit, args.output, "heldout", manifest["test_ids"], held_y, held),
        "official": report_split(args.audit, args.output, "official", range(len(official_y)), official_y, official),
    }
    submission = args.output / "submission.csv"
    pred = comp.argmax(1)
    summary["submission"] = export_submission(submission, columns, rows, [i for i, _ in rows], pred)
    if not torch.equal(read_predictions(submission, rows), pred):
        raise ValueError("Submission round trip failed")
    write_report(args.output / "submission.csv.metadata.json", {
        "checkpoint": info, "submission": summary["submission"], "template_sha256": sha256(template),
        "class_names": list(CLASS_NAMES), "tta": 2})
    write_report(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
