"""Diagnose shared mistakes and unlabeled disagreements; never use these rows for fitting."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from accuracy_data import load_data
from audit_generalization import load_series, read_predictions
from compare_accuracy import load_model, paired_deltas, summarize, write_report
from data import CLASS_NAMES
from fast_cifar import evaluation_logits
from predict import TestImages, cifar_pixels, read_template, validate_image_ids
from score_airbench import export_submission, predict_logits
from train_accuracy import EVAL_BATCH_SIZE, inference_context, normalize, read_json, sha256


SERIES = Path("runs/airbench_series/20261219T152947Z_1687471c")
REGMIXUP = Path("runs/airbench_series/20261219T213111Z_ffae7dc4")
DIST = Path("runs/distribution/20261219T214647Z_c58999c2")
HISTORY = {
    "96": (SERIES, "96", Path("submission_airbench96.csv")),
    "96-small": (SERIES, "96-small", Path("submission_airbench96-small.csv")),
    "regmixup": (REGMIXUP, "96-small", None),
    "flip1409": (Path("runs/airbench_study/flip/20261219T060739Z_75012050"), None,
                 Path("submission_airbench_flip_1409.csv")),
    "accuracy": (Path("runs/accuracy/20261219T024519Z_bec509ad"), None, Path("submission_accuracy.csv")),
    "control": (DIST / "control", "96-small", DIST / "submission_airbench96_small_control.csv"),
    "rebalanced": (DIST / "rebalanced", "96-small", DIST / "submission_airbench96_small_rebalanced.csv"),
}


def score_checkpoint(root, variant, manifest, inputs):
    split = read_json(root / "split.json")
    keys = ("samples_sha256", "pixels_sha256", "labels_sha256", "class_names", "test_ids")
    if (any(split[k] != manifest[k] for k in keys)
            or set(split["train_ids"] + split["val_ids"]).intersection(manifest["test_ids"])):
        raise ValueError(f"Different data or non-independent holdout: {root}")
    digest = sha256(root / "split.json")
    if variant:
        model, cfg = load_series(root, variant, digest)
        outputs = [predict_logits(model, images, cfg) for images in inputs]
        checkpoint = root / variant / "final.pt"
    else:
        device = torch.device("cuda")
        cfg = read_json(root / "config.json")
        model, _ = load_model(root, cfg, device)
        outputs = []
        with inference_context(device):
            for images in inputs:
                batches = [evaluation_logits(model, normalize(batch, device, cfg["mean"], cfg["std"]), 2)
                           for batch in images.split(EVAL_BATCH_SIZE)]
                outputs.append(torch.cat(batches).float().cpu())
        checkpoint = root / "best.pt"
    info = {"checkpoint": str(checkpoint), "sha256": sha256(checkpoint), "split_sha256": digest}
    return outputs, info


def pair_key(a, b):
    return "/".join(CLASS_NAMES[i] for i in sorted((a, b)))


def audit_rows(ids, filenames, logits, targets=None):
    """Only the seven pre-existing models define cohorts, even if a trial is included."""
    predictions = {name: scores.argmax(1) for name, scores in logits.items()}
    base = torch.stack([predictions[name] for name in HISTORY])
    counts = F.one_hot(base, num_classes=len(CLASS_NAMES)).sum(0)
    order = counts.argsort(dim=1, descending=True, stable=True)
    top = counts.amax(1)
    freq = counts.double() / len(HISTORY)
    entropy = -(freq * freq.clamp_min(1e-15).log2()).sum(1)
    prob = torch.stack([logits[name] for name in HISTORY]).float().softmax(2).topk(2).values
    margins = (prob[:, :, 0] - prob[:, :, 1]).mean(0)
    disagree = top < len(HISTORY)
    close = top <= 4
    records, pairs = [], Counter()
    wrong = (base != targets).sum(0) if targets is not None else None
    for i, (image_id, filename) in enumerate(zip(ids, filenames, strict=True)):
        a, b = order[i, :2].tolist()
        pair = pair_key(a, b) if disagree[i] else ""
        if pair:
            pairs[pair] += 1
        record = dict(id=image_id, filename=filename, mode_label=a, mode_votes=int(top[i]),
                      second_label=b if pair else "", second_votes=int(counts[i, b]),
                      vote_entropy=round(float(entropy[i]), 7), mean_margin=round(float(margins[i]), 7),
                      disagreement=int(disagree[i]), top_pair=pair, status="uncertain" if pair else "unanimous")
        if wrong is not None:
            n = int(wrong[i])
            record.update(true_label=int(targets[i]), wrong_count=n,
                          status="all_wrong" if n == len(HISTORY) else "majority_wrong" if n >= 4
                          else "some_wrong" if n else "all_correct")
        record.update({name: int(pred[i]) for name, pred in predictions.items()})
        records.append(record)
    records.sort(key=lambda r: (-r.get("wrong_count", 0), -r["vote_entropy"], r["mean_margin"], r["id"]))
    result = {"count": len(ids), "disagreement": int(disagree.sum()), "disagreement_rate": float(disagree.double().mean()),
              "mode_votes_at_most_4": int(close.sum()), "mode_vote_histogram": dict(sorted(Counter(top.tolist()).items())),
              "top_disputed_pairs": pairs.most_common(15)}
    if wrong is not None:
        all_wrong, repeated = wrong == len(HISTORY), wrong >= 4
        groups = {"overall": torch.ones_like(all_wrong), "all_wrong": all_wrong, "at_least_four_wrong": repeated,
                  "fewer_than_four_wrong": ~repeated, "disagreement": disagree, "mode_votes_at_most_4": close,
                  **{name: targets == i for i, name in enumerate(CLASS_NAMES)}}
        common_pairs = Counter(pair_key(int(targets[i]), int(order[i, 0]))
                               for i in repeated.nonzero().flatten().tolist() if targets[i] != order[i, 0])
        result.update(wrong_histogram=dict(sorted(Counter(wrong.tolist()).items())),
                      all_wrong=int(all_wrong.sum()), unanimous_wrong=int((all_wrong & ~disagree).sum()),
                      at_least_four_wrong=int(repeated.sum()), repeated_error_pairs=common_pairs.most_common(15),
                      repeated_by_true_class={name: int(((targets == i) & repeated).sum()) for i, name in enumerate(CLASS_NAMES)},
                      models=summarize(predictions, targets, groups))
        if "trial" in predictions:
            result["trial_vs"] = {
                name: paired_deltas({"tta": pred}, {"tta": predictions["trial"]}, targets, groups)["tta"]
                for name, pred in predictions.items() if name != "trial"
            }
    elif "trial" in predictions:
        result["trial_changes"] = {name: int((pred != predictions["trial"]).sum())
                                   for name, pred in predictions.items() if name != "trial"}
    return records, result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trial", type=Path, help="Trial run containing 96-small/final.pt and split.json")
    parser.add_argument("--official", action="store_true", help="Also audit deduplicated official CIFAR-10 test")
    parser.add_argument("--submission", type=Path, help="New CSV for the trial, ordered by sample_submission")
    args = parser.parse_args()
    if args.submission and (not args.trial or args.submission.suffix != ".csv" or args.submission.exists()
                            or args.submission.with_suffix(".csv.metadata.json").exists()):
        parser.error("Use --trial and choose a fresh .csv path")
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("heldout.csv", "competition.csv", "summary.json")):
        parser.error("Choose a fresh audit output directory")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    train, val, (test_x, test_y), manifest = load_data(cache_path="outputs/accuracy_pixels.pt")
    with Path("train_labels.csv").open(encoding="utf-8-sig", newline="") as file:
        names = {int(r["id"]): r["filename"] for r in csv.DictReader(file)}
    template = Path("sample_submission.csv")
    columns, rows = read_template(template)
    images = TestImages("test_images", transform=cifar_pixels)
    validate_image_ids(images, rows)
    positions = {image_id: i for i, image_id in enumerate(images.ids)}
    ordered = [positions[i] for i, _ in rows]
    comp_x = torch.stack([images[j] for j in ordered])
    summary = {
        "class_names": list(CLASS_NAMES), "cohort_models": list(HISTORY), "tta": 2,
        "notes": "Holdout labels are diagnostic only. Competition uncertainty is not a known mistake or private accuracy. "
                 "Plurality ties use the lower label index. Entropy in bits; margin averages top-two probability differences.",
        "runs": {},
    }
    runs = dict(HISTORY)
    if args.trial:
        runs["trial"] = (args.trial, "96-small", None)
    inputs = [test_x, comp_x]
    heldout, competition, external = {}, {}, {}
    if args.official:
        from external_shift import independent_images
        extra, extra_y, _, audit, _ = independent_images(
            None, torch.cat((train[0], val[0], test_x)), comp_x, "cuda")
        inputs.append(extra)
        summary["official_source"] = audit
    del train, val
    for name, (root, variant, saved) in runs.items():
        outputs, info = score_checkpoint(root, variant, manifest, inputs)
        heldout[name], competition[name] = outputs[:2]
        if args.official:
            external[name] = outputs[2]
        if saved is not None:
            if not torch.equal(read_predictions(saved, rows), competition[name].argmax(1)):
                raise ValueError(f"Predictions differ from {saved}")
            info.update(verified_csv=str(saved), csv_sha256=sha256(saved))
        summary["runs"][name] = info
        print(f"{name}: {int((heldout[name].argmax(1) == test_y).sum())}/{len(test_y)}", flush=True)
    if args.submission:
        pred = competition["trial"].argmax(1)
        args.submission.parent.mkdir(exist_ok=True, parents=True)
        submission = export_submission(args.submission, columns, rows, [i for i, _ in rows], pred)
        if not torch.equal(read_predictions(args.submission, rows), pred):
            raise ValueError("Submission does not round trip")
        summary["submission"] = submission
        write_report(args.submission.with_suffix(".csv.metadata.json"), {
            "checkpoint": summary["runs"]["trial"], "submission": submission,
            "template_sha256": sha256(template), "tta": 2, "class_names": list(CLASS_NAMES),
        })
    datasets = [
        ("heldout", manifest["test_ids"], [names[i] for i in manifest["test_ids"]], heldout, test_y),
        ("competition", [s for _, s in rows], [images.paths[j].name for j in ordered], competition, None),
    ]
    if args.official:
        # IDs refer to rows of the filtered test set, not the original CIFAR or competition IDs.
        datasets.append(("official", range(len(extra)), [""] * len(extra), external, extra_y))
    for key, ids, files, scores, labels in datasets:
        records, summary[key] = audit_rows(ids, files, scores, labels)
        if labels is None:
            focus = [r for r in records if r["mode_votes"] <= 4]
            # Surface uncertain consensus too; the models can share errors.
            consensus = sorted((r for r in records if not r["disagreement"]), key=lambda r: r["mean_margin"])
            focus += consensus[:50]
        else:
            focus = [r for r in records if r["wrong_count"] >= 4]
        with (args.output / (key + "_review.csv")).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(focus)
        with (args.output / (key + ".csv")).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(key, {k: v for k, v in summary[key].items() if k not in ("models", "trial_vs")}, flush=True)
    write_report(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
