"""Audit-only certificates for the fixed hard cohort; no prediction rules are fitted."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.special import softmax

from accuracy_data import load_data
from compare_accuracy import write_report
from external_shift import independent_images
from frozen_hard import DEFAULT_AUDIT, LOCKED, read_frozen
from hard_audit import HISTORY, score_checkpoint
from mine_recent import OOF
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from train_accuracy import read_json, sha256


def certificate(scores, truth):
    """Witness: a convex mixture of *rival columns* strictly beats truth in every row.

    No model weights are optimized. A positive witness implies some rival wins
    for every nonnegative weighted sum of the rows with nonzero combined mass.
    Discard numerical boundary cases instead of counting them as failures.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite models-by-classes scores")
    gap = scores - scores[:, truth, None]
    if np.any(gap.max(axis=1) == 0.):
        return None
    alone = gap.min(axis=0)
    if alone.max() > 1e-9:
        return {"rival": int(alone.argmax()), "minimum_gap": float(alone.max())}
    # Maximize the worst margin, then check the candidate explicitly. We do
    # not treat optimizer failure as a proof that the label is impossible.
    n = scores.shape[1]
    solution = linprog([0.] * n + [-1.], A_ub=np.column_stack((-gap, np.ones(len(gap)))),
                       b_ub=np.zeros(len(gap)), A_eq=[[1.] * n + [0.]], b_eq=[1.],
                       bounds=[(0., 1.)] * n + [(None, None)], method="highs")
    if not solution.success:
        return None
    coeff = solution.x[:-1].clip(0.)
    coeff[truth] = 0.
    if coeff.sum() <= 0:
        return None
    coeff /= coeff.sum()
    margin = float((gap @ coeff).min())
    if margin <= 1e-9:
        return None
    return {"rival_mixture": coeff.tolist(), "minimum_gap": margin}


def analyze(data, truth, ids):
    report = {}
    for label, matrix in [("logits", data), ("probabilities", softmax(data, axis=2))]:
        failures = {}
        for values, y, idx in zip(matrix, truth, ids, strict=True):
            proof = certificate(values, int(y))
            if proof is not None:
                failures[str(idx)] = proof
        count = len(matrix) - len(failures)
        report[label] = dict(certified_impossible=len(failures), upper_bound_count=count,
                             upper_bound_accuracy=count / len(matrix), certificates=failures)
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Folder with competition_24.json and official_hard_24.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report directory")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    train, val, held, manifest = load_data(cache_path="outputs/accuracy_pixels.pt")
    images = TestImages("test_images", transform=cifar_pixels)
    _, template = read_template("sample_submission.csv")
    validate_image_ids(images, template)
    order = {k: i for i, k in enumerate(images.ids)}
    comp = torch.stack([images[order[i]] for i, _ in template])
    x, y, _, source, _ = independent_images(None, torch.cat((train[0], val[0], held[0])), comp, "cuda")
    ref = read_json(DEFAULT_AUDIT / "summary.json")
    for k in ("sha256", "competition_pixels_sha256", "retained_indices_sha256", "retained_pixels_sha256"):
        if source[k] != ref["official_source"][k]:
            raise ValueError("Unexpected test set")
    _, _, hard = read_frozen(DEFAULT_AUDIT / "official.csv", range(len(y)), y)
    ids = hard.nonzero().flatten().tolist()
    labels = y[hard].numpy()
    with (args.archive / "official_hard_24.csv").open(newline="") as f:
        rows = {int(r["id"]): r for r in csv.DictReader(f)}
    if set(rows) != set(ids) or [int(rows[i]["true_label"]) for i in ids] != labels.tolist():
        raise ValueError("Unexpected historical rows")
    roots = read_json(args.archive / "competition_24.json")["runs"]
    runs = {key: (path, variant, ref["runs"][key]["sha256"]) for key, (path, variant, _) in HISTORY.items()}
    runs["oof"] = (OOF, "96-small", ref["runs"]["trial"]["sha256"])
    for key, path in roots.items():
        root = Path(path)
        runs[key] = (root, "96-small", read_json(root / "training_scores.json")["checkpoint_sha256"])
    if len(runs) != 24 or len({v[-1] for v in runs.values()}) != 24:
        raise ValueError("Expected 24 distinct checkpoints")
    logits = []
    hashes = {}
    # Preserve the original test batching for bit-level top-1 comparisons.
    for name, (root, variant, fingerprint) in runs.items():
        (z,), meta = score_checkpoint(root, variant, manifest, (x,))
        if meta["sha256"] != fingerprint or z[hard].argmax(1).tolist() != [int(rows[i][name]) for i in ids]:
            raise ValueError(f"Replay does not match {name}")
        logits.append(z[hard].numpy())
        hashes[name] = fingerprint
        print(name, "verified", flush=True)
    matrix = np.stack(logits, axis=1).astype(np.float64)
    report = analyze(matrix, labels, ids)
    scope = "Frozen six-view logits and probabilities; shared nonnegative model weights per image. Not a bound on new networks or training."
    report.update(scope=scope, models=hashes, hard_ids_sha256=LOCKED["official"][1],
                  n=len(ids), required=(95 * len(ids) + 99) // 100)
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "diagnostic_scores.npz", scores=matrix, ids=ids, labels=labels,
                        models=list(runs))
    report["archive_sha256"] = sha256(args.output / "diagnostic_scores.npz")
    write_report(args.output / "bounds.json", report)
    for key in ("logits", "probabilities"):
        print(key, report[key]["upper_bound_count"], "shared rival",
              sum("rival" in p for p in report[key]["certificates"].values()))


if __name__ == "__main__":
    main()
